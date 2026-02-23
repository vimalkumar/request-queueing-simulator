"""
SimPy-based discrete event simulation engine for the Haskell/K8s stack.

Models the full request path:
  Load Generator -> Istio LB -> Pod -> Haskell RTS (N caps) -> CFS -> CPU/IO

Each pod has N = min(haskell_n, floor(pod_cores)) capabilities, modeled as
individual per-capability FIFO queues with GHC-style work-stealing:
  - FIFO-local: each capability takes the oldest item from its own queue
  - Work-stealing: idle capabilities steal from the longest queue
  - No affinity: after IO, requests re-dispatch to the shortest queue

IO is interleaved N times between CPU phases:
  CPU_0 -> IO_0 -> CPU_1 -> IO_1 -> ... -> CPU_N
"""

import random
from collections import deque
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
    io_fraction: float = 0.0  # effective IO fraction for this request

    arrival_time: float = 0.0
    end_time: float = 0.0

    # Each entry: (phase_type, start_time, end_time)
    # phase_type is "wait", "cfs_wait", "cpu", or "io"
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

    @property
    def total_cfs_wait_time(self) -> float:
        return sum(e - s for typ, s, e in self.phases if typ == "cfs_wait")


# ---------------------------------------------------------------------------
# Host simulator — physical CPU cores as simpy.Resource
# ---------------------------------------------------------------------------

class HostSimulator:
    """One physical host with a fixed number of CPU cores."""

    def __init__(self, env: simpy.Environment, host_id: int, num_cores: int):
        self.env = env
        self.host_id = host_id
        self.cpu = simpy.Resource(env, capacity=num_cores)


# ---------------------------------------------------------------------------
# Pod simulator — per-capability work-stealing (GHC RTS model)
# ---------------------------------------------------------------------------

@dataclass
class _WaitingTicket:
    """A request waiting for a GHC capability."""
    event: object        # simpy.Event — triggered when a capability picks this up
    assigned_cap: int = -1


class PodSimulator:
    """One pod with N capabilities using GHC-style work-stealing scheduler.

    Each capability has its own deque (double-ended queue):
      - New threads append to back; owner takes from front (FIFO)
      - Idle capabilities steal from back of longest queue (newest item)
    After IO, requests re-dispatch to the shortest queue (no affinity).
    """

    def __init__(self, env: simpy.Environment, pod_id: int, config: SimConfig,
                 host: HostSimulator):
        self.env = env
        self.pod_id = pod_id
        self.config = config
        self.host = host
        self.host_id = host.host_id
        self.num_caps = config.effective_workers
        # Per-capability state
        self.cap_queues: List[deque] = [deque() for _ in range(self.num_caps)]
        self.cap_busy: List[bool] = [False] * self.num_caps
        self._next_cap = 0  # round-robin tiebreaker for dispatch
        self.in_flight = 0  # total requests at this pod (for LB visibility)
        self.records: List[RequestRecord] = []

    # -- Capability scheduling helpers --

    def _cap_load(self, cap_id: int) -> int:
        """Load on a capability: queued + (1 if busy)."""
        return len(self.cap_queues[cap_id]) + (1 if self.cap_busy[cap_id] else 0)

    def _pick_capability(self) -> int:
        """Choose capability with shortest queue. Ties broken by round-robin."""
        min_load = min(self._cap_load(i) for i in range(self.num_caps))
        for _ in range(self.num_caps):
            cap = self._next_cap
            self._next_cap = (self._next_cap + 1) % self.num_caps
            if self._cap_load(cap) == min_load:
                return cap
        return 0

    def _assign_ticket(self, cap_id: int, ticket: _WaitingTicket):
        """Grant capability cap_id to the waiting request."""
        self.cap_busy[cap_id] = True
        ticket.assigned_cap = cap_id
        ticket.event.succeed()

    def _wake_capability(self, cap_id: int):
        """If capability is idle and has work queued, start processing."""
        if not self.cap_busy[cap_id] and self.cap_queues[cap_id]:
            ticket = self.cap_queues[cap_id].popleft()  # FIFO: front = oldest
            self._assign_ticket(cap_id, ticket)

    def _capability_became_free(self, cap_id: int):
        """Called when a capability finishes a CPU phase."""
        self.cap_busy[cap_id] = False
        # 1. Check own queue (FIFO — take oldest from front)
        if self.cap_queues[cap_id]:
            ticket = self.cap_queues[cap_id].popleft()
            self._assign_ticket(cap_id, ticket)
            return
        # 2. Try work-stealing (only if multiple capabilities)
        if self.num_caps > 1:
            self.env.process(self._steal_for(cap_id))

    def _steal_for(self, cap_id: int):
        """Work-stealing process: idle capability steals from longest queue."""
        # Steal overhead delay
        if self.config.steal_overhead_ms > 0:
            yield self.env.timeout(self.config.steal_overhead_ms)
        # Re-check: did work arrive or did someone else assign us?
        if self.cap_busy[cap_id]:
            return
        if self.cap_queues[cap_id]:
            ticket = self.cap_queues[cap_id].popleft()
            self._assign_ticket(cap_id, ticket)
            return
        # Find donor with longest queue
        donor_id = max(range(self.num_caps), key=lambda i: len(self.cap_queues[i]))
        if not self.cap_queues[donor_id]:
            return  # nothing to steal
        # Steal from back of donor's queue (newest item — GHC schedulePushWork)
        stolen = self.cap_queues[donor_id].pop()
        self._assign_ticket(cap_id, stolen)

    def _acquire_capability(self, record: RequestRecord):
        """Sub-generator: dispatch to a capability queue, wait for assignment.

        Yields SimPy events. Returns the assigned capability id.
        """
        cap_id = self._pick_capability()
        ticket = _WaitingTicket(event=self.env.event())
        # Push to back of deque (FIFO — new threads go to end of run queue)
        self.cap_queues[cap_id].append(ticket)
        self._wake_capability(cap_id)
        # Wait until some capability (own or stealer) picks us up
        wait_start = self.env.now
        yield ticket.event
        record.phases.append(("wait", wait_start, self.env.now))
        return ticket.assigned_cap

    # -- Request processing --

    def _run_cpu_phase(self, record, cap_id, cpu_duration):
        """Run a single CPU phase with GHC-style preemption.

        GHC preempts the running green thread every ~20ms (context_switch_interval_ms)
        so other threads in the same capability's run queue get a turn.
        If no other threads are waiting, the current thread continues uninterrupted.

        Yields SimPy events.  Returns the (possibly changed) cap_id.
        """
        preempt_ms = self.config.context_switch_interval_ms
        remaining = cpu_duration

        # Acquire physical core (CFS scheduling)
        cfs_start = self.env.now
        core_req = self.host.cpu.request()
        yield core_req
        if self.env.now > cfs_start:
            record.phases.append(("cfs_wait", cfs_start, self.env.now))

        cpu_start = self.env.now

        while remaining > 0:
            quantum = min(remaining, preempt_ms) if preempt_ms > 0 else remaining
            yield self.env.timeout(quantum)
            remaining -= quantum

            # Preempt only if other green threads are waiting on this cap
            if remaining > 0 and self.cap_queues[cap_id]:
                # Record CPU slice so far
                record.phases.append(("cpu", cpu_start, self.env.now))
                # Release core and capability — let queued thread run
                self.host.cpu.release(core_req)
                self._capability_became_free(cap_id)
                # Re-acquire (goes to back of the line)
                cap_id = yield from self._acquire_capability(record)
                # Re-acquire physical core
                cfs_start = self.env.now
                core_req = self.host.cpu.request()
                yield core_req
                if self.env.now > cfs_start:
                    record.phases.append(("cfs_wait", cfs_start, self.env.now))
                cpu_start = self.env.now

        # Record final CPU slice
        record.phases.append(("cpu", cpu_start, self.env.now))
        self.host.cpu.release(core_req)
        return cap_id

    def process_request(self, record: RequestRecord):
        """SimPy generator: process one request through interleaved CPU/IO phases.

        Request lifecycle per CPU phase:
          acquire GHC cap -> acquire host CPU core (CFS) -> run CPU (with preemption)
            -> release host CPU core -> release GHC cap
        During IO: neither GHC cap nor host core is held.
        """
        cfg = self.config
        total_svc = record.service_time_ms
        io_frac = record.io_fraction
        cpu_time_total = total_svc * (1 - io_frac)
        io_time_total = total_svc * io_frac
        # CPU slowdown: utilization headroom only (CFS contention is dynamic)
        cpu_factor = 1.0 / cfg.target_cpu_utilization
        n_io = cfg.io_interleaves

        if io_frac == 0 or n_io == 0:
            # Pure CPU: single phase (with preemption)
            cap_id = yield from self._acquire_capability(record)
            cap_id = yield from self._run_cpu_phase(
                record, cap_id, cpu_time_total * cpu_factor,
            )
            self._capability_became_free(cap_id)
        else:
            n_cpu = n_io + 1
            cpu_per = cpu_time_total * cpu_factor / n_cpu
            io_per = io_time_total / n_io

            for phase_idx in range(n_cpu):
                # Acquire capability (re-dispatched each time — no affinity)
                cap_id = yield from self._acquire_capability(record)
                cap_id = yield from self._run_cpu_phase(
                    record, cap_id, cpu_per,
                )
                self._capability_became_free(cap_id)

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
            # matching how Istio counts active HTTP connections.
            # Break ties randomly to avoid systematic bias toward low-index pods.
            min_conn = min(p.in_flight for p in self.pods)
            candidates = [p for p in self.pods if p.in_flight == min_conn]
            return self._rng.choice(candidates)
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
        # Per-tier io_fraction overrides global; None means use global
        eff_io = tier.io_fraction if tier.io_fraction is not None else config.io_fraction

        record = RequestRecord(
            request_id=next(counter),
            producer_id=producer_id,
            pod_id=pod.pod_id,
            tier_name=tier.name,
            service_time_ms=tier.service_time_ms,
            io_fraction=eff_io,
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

    hosts = {h: HostSimulator(env, h, config.cores_per_host)
             for h in range(config.num_hosts)}
    host_assignments = config.pod_host_assignment()
    pods = [PodSimulator(env, i, config, hosts[host_assignments[i]])
            for i in range(config.num_pods)]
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
        "mean_cfs_wait": float(np.mean([r.total_cfs_wait_time for r in records])),
        "mean_cpu": float(np.mean([r.total_cpu_time for r in records])),
        "mean_io": float(np.mean([r.total_io_time for r in records])),
    }
