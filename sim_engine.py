"""
SimPy-based discrete event simulation engine for the Haskell/K8s stack.

Models the full request path:
  Load Generator -> Istio LB (round-robin) -> Pod -> Haskell RTS (N caps) -> CFS -> CPU/IO

Each pod has `effective_workers = min(N, floor(pod_cores))` worker slots modeled
as a SimPy Resource. During IO phases, the worker slot is released (modeling GHC
releasing the capability during async IO), allowing other requests to use it.

IO is interleaved N times between CPU phases:
  CPU_0 -> IO_0 -> CPU_1 -> IO_1 -> ... -> CPU_N
"""

import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import simpy

from sim_config import SimConfig, RequestTier


# ---------------------------------------------------------------------------
# Per-request record
# ---------------------------------------------------------------------------

@dataclass
class RequestRecord:
    """Per-request record with phase-level timestamps."""
    request_id: int
    producer_id: int
    pod_id: int
    tier_name: str
    service_time_ms: float

    arrival_time: float = 0.0
    end_time: float = 0.0

    # Each entry: (phase_type, start_time, end_time)
    # phase_type is "wait", "cpu", or "io"
    phases: list = field(default_factory=list)

    @property
    def total_time(self) -> float:
        return self.end_time - self.arrival_time

    @property
    def total_wait_time(self) -> float:
        return sum(e - s for typ, s, e in self.phases if typ == "wait")

    @property
    def total_cpu_time(self) -> float:
        return sum(e - s for typ, s, e in self.phases if typ == "cpu")

    @property
    def total_io_time(self) -> float:
        return sum(e - s for typ, s, e in self.phases if typ == "io")


# ---------------------------------------------------------------------------
# Pod simulator
# ---------------------------------------------------------------------------

class PodSimulator:
    """One pod with N effective worker slots (SimPy Resource)."""

    def __init__(self, env: simpy.Environment, pod_id: int, config: SimConfig):
        self.env = env
        self.pod_id = pod_id
        self.config = config
        self.host_id = config.pod_host_assignment()[pod_id]
        self.overcommit = config.overcommit_for_pod(pod_id)
        self.workers = simpy.Resource(env, capacity=config.effective_workers)
        self.in_flight = 0  # total requests at this pod (including IO phase)
        self.records: List[RequestRecord] = []

    def process_request(self, record: RequestRecord):
        """SimPy generator: process one request through interleaved CPU/IO phases."""
        cfg = self.config
        total_svc = record.service_time_ms
        cpu_time_total = total_svc * (1 - cfg.io_fraction)
        io_time_total = total_svc * cfg.io_fraction
        # CPU slowdown: overcommit (physical contention) + utilization headroom
        cpu_factor = self.overcommit / cfg.target_cpu_utilization
        n_io = cfg.io_interleaves

        if cfg.io_fraction == 0 or n_io == 0:
            # Pure CPU: single phase, no worker release
            wait_start = self.env.now
            with self.workers.request() as req:
                yield req
                record.phases.append(("wait", wait_start, self.env.now))
                cpu_start = self.env.now
                yield self.env.timeout(cpu_time_total * cpu_factor)
                record.phases.append(("cpu", cpu_start, self.env.now))
        else:
            n_cpu = n_io + 1
            cpu_per = cpu_time_total * cpu_factor / n_cpu
            io_per = io_time_total / n_io

            for phase_idx in range(n_cpu):
                # CPU phase: acquire worker, compute, release
                wait_start = self.env.now
                with self.workers.request() as req:
                    yield req
                    record.phases.append(("wait", wait_start, self.env.now))
                    cpu_start = self.env.now
                    yield self.env.timeout(cpu_per)
                    record.phases.append(("cpu", cpu_start, self.env.now))
                # Worker released — models GHC releasing capability during IO

                # IO phase (if not the last CPU phase)
                if phase_idx < n_io:
                    io_start = self.env.now
                    yield self.env.timeout(io_per)
                    record.phases.append(("io", io_start, self.env.now))

        record.end_time = self.env.now
        self.in_flight -= 1
        self.records.append(record)


# ---------------------------------------------------------------------------
# Load balancer
# ---------------------------------------------------------------------------

class LoadBalancer:
    """Istio gateway load balancer with configurable strategy."""

    def __init__(self, pods: List[PodSimulator], strategy: str = "ROUND_ROBIN",
                 rng: Optional[random.Random] = None):
        self.pods = pods
        self.strategy = strategy
        self._next = 0
        self._rng = rng or random.Random()

    def dispatch(self) -> PodSimulator:
        if self.strategy == "RANDOM":
            return self._rng.choice(self.pods)
        elif self.strategy == "LEAST_CONN":
            # Count ALL in-flight requests (including those in IO phase),
            # matching how Istio counts active HTTP connections
            return min(self.pods, key=lambda p: p.in_flight)
        else:  # ROUND_ROBIN (default)
            pod = self.pods[self._next]
            self._next = (self._next + 1) % len(self.pods)
            return pod


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _choose_tier(tiers, rng: random.Random) -> RequestTier:
    r = rng.random()
    cumulative = 0.0
    for tier in tiers:
        cumulative += tier.percentage
        if r < cumulative:
            return tier
    return tiers[-1]


def _producer_process(env, producer_id, lb, config, rng, counter):
    """SimPy process: one load-generating producer (closed-loop).

    Requests are serialized: the producer waits for each request to complete
    before sending the next one, plus an optional inter-request gap.
    """
    for _ in range(config.requests_per_producer):
        tier = _choose_tier(config.tiers, rng)
        pod = lb.dispatch()
        pod.in_flight += 1  # Track immediately so LEAST_CONN sees it

        record = RequestRecord(
            request_id=next(counter),
            producer_id=producer_id,
            pod_id=pod.pod_id,
            tier_name=tier.name,
            service_time_ms=tier.service_time_ms,
            arrival_time=env.now,
        )

        # Wait for this request to complete before sending the next
        yield env.process(pod.process_request(record))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_simulation(config: SimConfig) -> List[RequestRecord]:
    """Run the full simulation and return all request records sorted by arrival."""
    rng = random.Random(config.seed)
    env = simpy.Environment()

    pods = [PodSimulator(env, i, config) for i in range(config.num_pods)]
    lb = LoadBalancer(pods, strategy=config.lb_strategy, rng=rng)
    counter = iter(range(config.total_requests))

    for p in range(config.num_producers):
        env.process(_producer_process(env, p, lb, config, rng, counter))

    env.run()

    all_records: List[RequestRecord] = []
    for pod in pods:
        all_records.extend(pod.records)

    all_records.sort(key=lambda r: r.arrival_time)
    return all_records


def compute_metrics(records: List[RequestRecord]) -> dict:
    """Compute summary statistics from request records. Times in ms."""
    if not records:
        return {}

    total_times = np.array([r.total_time for r in records])
    wait_times = np.array([r.total_wait_time for r in records])

    return {
        "count": len(records),
        "mean": float(np.mean(total_times)),
        "median": float(np.median(total_times)),
        "p50": float(np.percentile(total_times, 50)),
        "p90": float(np.percentile(total_times, 90)),
        "p95": float(np.percentile(total_times, 95)),
        "p99": float(np.percentile(total_times, 99)),
        "p999": float(np.percentile(total_times, 99.9)),
        "max": float(np.max(total_times)),
        "std": float(np.std(total_times)),
        "mean_wait": float(np.mean(wait_times)),
        "mean_cpu": float(np.mean([r.total_cpu_time for r in records])),
        "mean_io": float(np.mean([r.total_io_time for r in records])),
    }
