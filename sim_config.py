"""
Configuration dataclasses for the enhanced queuing simulator.

Models the full Haskell/K8s stack:
  Load Generator -> Istio LB -> Pod (CFS) -> Haskell RTS (N caps) -> CPU/IO
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass(frozen=True)
class RequestTier:
    """One tier of request workload (e.g., 'light', 'heavy')."""
    name: str
    percentage: float       # 0.0-1.0, must sum to 1.0 across all tiers
    service_time_ms: float  # total service time (CPU + IO) for this tier
    io_fraction: Optional[float] = None  # per-tier override; None = use global


@dataclass(frozen=True)
class SimConfig:
    """Full simulation configuration. Frozen for use as st.cache_data key."""

    # Request tiers
    tiers: tuple = (
        RequestTier("Tier 1", 0.50, 50.0),
        RequestTier("Tier 2", 0.30, 75.0),
        RequestTier("Tier 3", 0.10, 150.0),
        RequestTier("Tier 4", 0.10, 200.0),
    )

    # IO model
    io_fraction: float = 0.6      # 0.0 = pure CPU, 0.6 = 60% IO
    io_interleaves: int = 5       # number of IO phases interleaved between CPU phases

    # Infrastructure — physical hosts
    num_hosts: int = 10            # number of physical nodes in the cluster
    cores_per_host: int = 4        # CPU cores per physical node

    # Infrastructure — pods
    pod_cpu_cores: float = 1.0     # Kubernetes CPU limit per pod
    haskell_n: int = 1             # GHC RTS -N flag (capabilities)
    num_pods: int = 16             # number of pods behind LB
    target_cpu_utilization: float = 0.7  # target pod CPU utilization (0.0-1.0)
    steal_overhead_ms: float = 0.01      # GHC work-stealing overhead per steal (ms)
    context_switch_interval_ms: float = 20.0  # GHC -C flag: preempt green thread after this many ms

    # Load balancing (Istio gateway)
    lb_strategy: str = "LEAST_CONN"  # ROUND_ROBIN, RANDOM, LEAST_CONN

    # Load generation (closed-loop: each producer waits for completion before next)
    num_producers: int = 100       # parallel load generator threads
    requests_per_producer: int = 200

    # Simulation
    seed: int = 42

    @property
    def effective_workers(self) -> int:
        """min(N, floor(pod_cores)) — the per-pod concurrency bottleneck."""
        return max(1, min(self.haskell_n, int(self.pod_cpu_cores)))

    @property
    def total_physical_cores(self) -> int:
        return self.num_hosts * self.cores_per_host

    def pod_host_assignment(self) -> List[int]:
        """Round-robin assignment of pods to hosts. Returns host_id per pod."""
        return [pod_id % self.num_hosts for pod_id in range(self.num_pods)]

    def pods_per_host(self) -> List[int]:
        """Number of pods on each host."""
        counts = [0] * self.num_hosts
        for host_id in self.pod_host_assignment():
            counts[host_id] += 1
        return counts

    def overcommit_by_host(self) -> List[float]:
        """Per-host CPU overcommit factor. >1.0 means pods claim more CPU than host has."""
        pph = self.pods_per_host()
        return [
            max(1.0, (pph[h] * self.pod_cpu_cores) / self.cores_per_host)
            for h in range(self.num_hosts)
        ]

    def overcommit_for_pod(self, pod_id: int) -> float:
        """Overcommit factor for a specific pod, based on its host."""
        host_id = pod_id % self.num_hosts
        pods_on_host = self.pods_per_host()[host_id]
        return max(1.0, (pods_on_host * self.pod_cpu_cores) / self.cores_per_host)

    @property
    def max_overcommit(self) -> float:
        """Worst-case overcommit across all hosts."""
        return max(self.overcommit_by_host())

    @property
    def avg_service_time_ms(self) -> float:
        return sum(t.percentage * t.service_time_ms for t in self.tiers)

    @property
    def total_requests(self) -> int:
        return self.num_producers * self.requests_per_producer
