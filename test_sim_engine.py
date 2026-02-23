"""
Comprehensive tests for the simulation engine.

Covers:
  1. LEAST_CONN load balancing — dispatches to pod with fewest in-flight
  2. Haskell -N capabilities — N=1 serializes, N>1 allows concurrency
  3. GHC capability IO preemptive scheduling — IO releases the cap
  4. Work-stealing between capabilities
  5. CFS dynamic contention — host CPU cores as simpy.Resource
  6. IO preempts CFS core hold — core released during IO phases
  7. Phase accounting — all phase types recorded correctly
  8. compute_metrics — all keys present including mean_cfs_wait
"""

import dataclasses
import random
from collections import Counter

import pytest
import simpy

from sim_config import SimConfig, RequestTier
from sim_engine import (
    HostSimulator,
    LoadBalancer,
    PodSimulator,
    RequestRecord,
    compute_metrics,
    run_simulation,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pure_cpu_config(**overrides) -> SimConfig:
    """Minimal config: pure CPU, no IO, single tier."""
    defaults = dict(
        tiers=(RequestTier("only", 1.0, 100.0),),
        io_fraction=0.0,
        io_interleaves=0,
        num_hosts=1,
        cores_per_host=64,  # plenty of cores so no CFS contention by default
        pod_cpu_cores=4.0,
        haskell_n=1,
        num_pods=2,
        target_cpu_utilization=1.0,  # no utilization overhead
        steal_overhead_ms=0.0,
        lb_strategy="ROUND_ROBIN",
        num_producers=2,
        requests_per_producer=10,
        seed=42,
    )
    defaults.update(overrides)
    return SimConfig(**defaults)


def _io_config(**overrides) -> SimConfig:
    """Config with IO: 50% IO, 5 interleaves."""
    defaults = dict(
        tiers=(RequestTier("only", 1.0, 100.0),),
        io_fraction=0.5,
        io_interleaves=5,
        num_hosts=1,
        cores_per_host=64,
        pod_cpu_cores=4.0,
        haskell_n=1,
        num_pods=2,
        target_cpu_utilization=1.0,
        steal_overhead_ms=0.0,
        lb_strategy="ROUND_ROBIN",
        num_producers=2,
        requests_per_producer=10,
        seed=42,
    )
    defaults.update(overrides)
    return SimConfig(**defaults)


# =========================================================================
# 1. LEAST_CONN Load Balancing
# =========================================================================

class TestLeastConnLB:
    """LEAST_CONN should route to the pod with fewest in-flight requests."""

    def test_least_conn_picks_lowest_inflight(self):
        """With differing in_flight counts, LEAST_CONN always picks the lowest."""
        env = simpy.Environment()
        cfg = _pure_cpu_config(num_pods=3, lb_strategy="LEAST_CONN")
        host = HostSimulator(env, 0, 64)
        pods = [PodSimulator(env, i, cfg, host) for i in range(3)]

        # Manually set in_flight: pod0=5, pod1=2, pod2=8
        pods[0].in_flight = 5
        pods[1].in_flight = 2
        pods[2].in_flight = 8

        lb = LoadBalancer(pods, strategy="LEAST_CONN")
        chosen = lb.dispatch()
        assert chosen.pod_id == 1, "Should pick pod with lowest in_flight"

    def test_least_conn_spreads_load(self):
        """Full simulation with LEAST_CONN should distribute requests across pods."""
        cfg = _pure_cpu_config(
            num_pods=4, lb_strategy="LEAST_CONN",
            num_producers=20, requests_per_producer=50,
        )
        records = run_simulation(cfg)
        pod_counts = Counter(r.pod_id for r in records)

        # All pods should have requests
        assert len(pod_counts) == 4
        counts = list(pod_counts.values())
        # Spread should be reasonable — no pod gets more than 2x the min
        assert max(counts) <= 2 * min(counts), (
            f"LEAST_CONN spread too uneven: {pod_counts}"
        )

    def test_least_conn_no_systematic_bias(self):
        """LEAST_CONN should not systematically favour low-index pods.
        With more producers than pods, all pods should get roughly equal load
        (not biased by list position in tie-breaking)."""
        cfg = _pure_cpu_config(
            num_pods=40, lb_strategy="LEAST_CONN",
            num_producers=100, requests_per_producer=50,
            num_hosts=10, cores_per_host=4, pod_cpu_cores=1.0, haskell_n=1,
        )
        records = run_simulation(cfg)
        pod_counts = Counter(r.pod_id for r in records)

        low_half = sum(pod_counts.get(p, 0) for p in range(20))
        high_half = sum(pod_counts.get(p, 0) for p in range(20, 40))

        # Both halves should have similar counts — ratio within 10%
        ratio = high_half / low_half if low_half > 0 else 0
        assert 0.90 <= ratio <= 1.10, (
            f"Pod imbalance: pods 0-19 got {low_half}, pods 20-39 got {high_half}, "
            f"ratio={ratio:.3f} (expected ~1.0)"
        )

    def test_least_conn_vs_round_robin_tail_latency(self):
        """LEAST_CONN should have better or equal tail latency than ROUND_ROBIN
        under mixed-tier load (since it avoids piling onto busy pods)."""
        base = dict(
            tiers=(
                RequestTier("fast", 0.8, 20.0),
                RequestTier("slow", 0.2, 500.0),
            ),
            num_pods=4, haskell_n=4, pod_cpu_cores=4.0,
            num_producers=20, requests_per_producer=50,
            num_hosts=2, cores_per_host=8,
        )
        rr = run_simulation(_pure_cpu_config(**base, lb_strategy="ROUND_ROBIN"))
        lc = run_simulation(_pure_cpu_config(**base, lb_strategy="LEAST_CONN"))

        rr_m = compute_metrics(rr)
        lc_m = compute_metrics(lc)

        # LEAST_CONN p99 should not be dramatically worse than RR
        # (it's typically better; we just assert not 2x worse)
        assert lc_m["p99"] <= rr_m["p99"] * 2.0


# =========================================================================
# 2. Haskell -N Capabilities
# =========================================================================

class TestHaskellNCaps:
    """Haskell -N controls per-pod CPU concurrency."""

    def test_n1_serializes_cpu(self):
        """N=1: only one green thread executes CPU at a time per pod.
        With pure CPU and 1 pod, requests must be serial, so total time
        should be close to sum of all service times."""
        cfg = _pure_cpu_config(
            haskell_n=1, pod_cpu_cores=4.0, num_pods=1,
            num_producers=1, requests_per_producer=5,
        )
        records = run_simulation(cfg)
        total_sim_time = max(r.end_time for r in records)
        sum_svc = sum(r.service_time_ms for r in records)

        # With N=1, pure CPU, 1 producer (closed-loop serial), total sim time
        # should be ~= sum of service times (the producer waits between requests)
        assert abs(total_sim_time - sum_svc) < 1.0, (
            f"N=1 serial expected ~{sum_svc}ms, got {total_sim_time}ms"
        )

    def test_n4_allows_concurrency(self):
        """N=4 with multiple producers: requests should overlap, reducing
        total wall-clock time vs N=1."""
        base = dict(
            pod_cpu_cores=4.0, num_pods=1,
            num_producers=4, requests_per_producer=10,
            cores_per_host=64,
        )
        r_n1 = run_simulation(_pure_cpu_config(haskell_n=1, **base))
        r_n4 = run_simulation(_pure_cpu_config(haskell_n=4, **base))

        t_n1 = max(r.end_time for r in r_n1)
        t_n4 = max(r.end_time for r in r_n4)

        # N=4 should be noticeably faster than N=1
        assert t_n4 < t_n1 * 0.9, (
            f"N=4 ({t_n4:.0f}ms) should be faster than N=1 ({t_n1:.0f}ms)"
        )

    def test_effective_workers_capped_by_pod_cores(self):
        """effective_workers = min(N, floor(pod_cores)). N=8 with 2-core pod
        should behave like N=2."""
        cfg_n8 = _pure_cpu_config(
            haskell_n=8, pod_cpu_cores=2.0,
            num_pods=1, num_producers=4, requests_per_producer=20,
        )
        cfg_n2 = _pure_cpu_config(
            haskell_n=2, pod_cpu_cores=2.0,
            num_pods=1, num_producers=4, requests_per_producer=20,
        )
        assert cfg_n8.effective_workers == 2
        assert cfg_n2.effective_workers == 2

        r_n8 = run_simulation(cfg_n8)
        r_n2 = run_simulation(cfg_n2)
        m_n8 = compute_metrics(r_n8)
        m_n2 = compute_metrics(r_n2)

        # Should produce very similar mean latencies (same effective workers)
        assert abs(m_n8["mean"] - m_n2["mean"]) / m_n2["mean"] < 0.05, (
            f"N=8/2core ({m_n8['mean']:.1f}) should match N=2/2core ({m_n2['mean']:.1f})"
        )


# =========================================================================
# 3. GHC Capability IO Preemptive Scheduling
# =========================================================================

class TestIOPreemption:
    """During IO, the GHC capability is released, allowing other threads to run."""

    def test_io_releases_capability(self):
        """With N=1 and IO, multiple concurrent requests should overlap:
        while one does IO (cap released), another can do CPU."""
        # N=1, 50% IO — if IO didn't release cap, latency would be serial
        cfg_io = _io_config(
            haskell_n=1, num_pods=1,
            num_producers=4, requests_per_producer=10,
        )
        cfg_no_io = _pure_cpu_config(
            haskell_n=1, num_pods=1,
            num_producers=4, requests_per_producer=10,
        )
        r_io = run_simulation(cfg_io)
        r_no_io = run_simulation(cfg_no_io)

        t_io = max(r.end_time for r in r_io)
        t_no_io = max(r.end_time for r in r_no_io)

        # With IO releasing the cap, total wall clock should be lower
        # because requests overlap during IO phases
        assert t_io < t_no_io, (
            f"IO ({t_io:.0f}ms) should be faster than pure CPU ({t_no_io:.0f}ms) "
            f"because IO releases the capability"
        )

    def test_io_phases_recorded(self):
        """Records with IO should have interleaved cpu/io phases."""
        cfg = _io_config(
            haskell_n=1, num_pods=1,
            num_producers=1, requests_per_producer=1,
            io_interleaves=3,
        )
        records = run_simulation(cfg)
        assert len(records) == 1
        rec = records[0]

        phase_types = [p[0] for p in rec.phases]
        # Should have: wait, [cfs_wait?], cpu, io, wait, [cfs_wait?], cpu, io, ...
        # Filter to just cpu/io
        cpu_io = [p for p in phase_types if p in ("cpu", "io")]
        # 3 interleaves => 4 cpu, 3 io => cpu,io,cpu,io,cpu,io,cpu
        assert cpu_io == ["cpu", "io", "cpu", "io", "cpu", "io", "cpu"], (
            f"Expected interleaved CPU/IO pattern, got {cpu_io}"
        )

    def test_io_time_accounting(self):
        """total_io_time and total_cpu_time should roughly match the configured fractions."""
        cfg = _io_config(
            haskell_n=1, num_pods=1,
            num_producers=1, requests_per_producer=1,
            io_interleaves=5,
            io_fraction=0.6,
        )
        records = run_simulation(cfg)
        rec = records[0]

        # service_time = 100ms, io_fraction=0.6 => CPU=40ms, IO=60ms
        assert abs(rec.total_cpu_time - 40.0) < 0.1
        assert abs(rec.total_io_time - 60.0) < 0.1


# =========================================================================
# 4. Work-Stealing Between Capabilities
# =========================================================================

class TestWorkStealing:
    """When one capability is idle and another has queued work, stealing occurs."""

    def test_stealing_activates_idle_cap(self):
        """With N=2 and unbalanced load, the idle capability should steal work
        and reduce latency vs having it queue on one cap."""
        # 2 caps, many requests from 1 producer (closed-loop, so serial)
        # plus other producers to create queue imbalance
        cfg = _pure_cpu_config(
            haskell_n=2, pod_cpu_cores=2.0, num_pods=1,
            num_producers=4, requests_per_producer=20,
            steal_overhead_ms=0.0,
        )
        records = run_simulation(cfg)
        m = compute_metrics(records)

        # With 2 caps and stealing, mean wait should be less than
        # if everything serialized on 1 cap
        cfg_n1 = dataclasses.replace(cfg, haskell_n=1, pod_cpu_cores=2.0)
        r_n1 = run_simulation(cfg_n1)
        m_n1 = compute_metrics(r_n1)

        assert m["mean_wait"] < m_n1["mean_wait"], (
            f"N=2 mean_wait ({m['mean_wait']:.1f}) should be less than "
            f"N=1 mean_wait ({m_n1['mean_wait']:.1f}) due to work stealing"
        )

    def test_steal_overhead_adds_latency(self):
        """Non-zero steal overhead should increase latency slightly."""
        base = dict(
            haskell_n=2, pod_cpu_cores=2.0, num_pods=1,
            num_producers=4, requests_per_producer=20,
        )
        r_fast = run_simulation(_pure_cpu_config(steal_overhead_ms=0.0, **base))
        r_slow = run_simulation(_pure_cpu_config(steal_overhead_ms=1.0, **base))

        m_fast = compute_metrics(r_fast)
        m_slow = compute_metrics(r_slow)

        # Higher steal overhead should increase mean latency (or at worst be equal)
        assert m_slow["mean"] >= m_fast["mean"] - 1.0, (
            f"steal_overhead=1.0 ({m_slow['mean']:.1f}) should not be faster "
            f"than steal_overhead=0.0 ({m_fast['mean']:.1f})"
        )


# =========================================================================
# 5. CFS Dynamic Contention (Host CPU Cores)
# =========================================================================

class TestCFSContention:
    """Physical host CPU cores modeled as simpy.Resource — dynamic contention."""

    def test_no_cfs_wait_when_cores_abundant(self):
        """When host has more cores than active pods, no CFS wait."""
        cfg = _pure_cpu_config(
            num_hosts=1, cores_per_host=64,  # way more than needed
            num_pods=2, pod_cpu_cores=2.0, haskell_n=2,
            num_producers=2, requests_per_producer=10,
        )
        records = run_simulation(cfg)
        m = compute_metrics(records)

        assert m["mean_cfs_wait"] == 0.0, (
            f"Expected no CFS wait with 64 cores, got {m['mean_cfs_wait']:.2f}ms"
        )
        # Verify no cfs_wait phases in any record
        for r in records:
            cfs_phases = [p for p in r.phases if p[0] == "cfs_wait"]
            assert len(cfs_phases) == 0

    def test_cfs_wait_under_heavy_overcommit(self):
        """Many pods on few cores should cause significant CFS wait."""
        cfg = _pure_cpu_config(
            num_hosts=1, cores_per_host=1,  # 1 core!
            num_pods=4, pod_cpu_cores=1.0, haskell_n=1,
            num_producers=4, requests_per_producer=10,
        )
        records = run_simulation(cfg)
        m = compute_metrics(records)

        assert m["mean_cfs_wait"] > 0.0, (
            f"Expected CFS wait with 4 pods on 1 core, got {m['mean_cfs_wait']:.2f}ms"
        )

    def test_cfs_wait_scales_with_overcommit(self):
        """More overcommit -> more CFS wait."""
        # Low overcommit: 2 pods on 1 host with 4 cores
        cfg_low = _pure_cpu_config(
            num_hosts=1, cores_per_host=4,
            num_pods=2, pod_cpu_cores=1.0, haskell_n=1,
            num_producers=8, requests_per_producer=20,
        )
        # High overcommit: 8 pods on 1 host with 2 cores
        cfg_high = _pure_cpu_config(
            num_hosts=1, cores_per_host=2,
            num_pods=8, pod_cpu_cores=1.0, haskell_n=1,
            num_producers=8, requests_per_producer=20,
        )
        m_low = compute_metrics(run_simulation(cfg_low))
        m_high = compute_metrics(run_simulation(cfg_high))

        assert m_high["mean_cfs_wait"] > m_low["mean_cfs_wait"], (
            f"High overcommit CFS wait ({m_high['mean_cfs_wait']:.1f}) should exceed "
            f"low overcommit ({m_low['mean_cfs_wait']:.1f})"
        )

    def test_host_simulator_resource_capacity(self):
        """HostSimulator creates a simpy.Resource with correct capacity."""
        env = simpy.Environment()
        host = HostSimulator(env, host_id=7, num_cores=16)
        assert host.host_id == 7
        assert host.cpu.capacity == 16

    def test_pods_on_same_host_share_cores(self):
        """Two pods on the same host should contend for the same CPU resource.
        With 1 core and 2 pods doing CPU work simultaneously, CFS wait appears."""
        cfg = _pure_cpu_config(
            num_hosts=1, cores_per_host=1,
            num_pods=2, pod_cpu_cores=1.0, haskell_n=1,
            num_producers=2, requests_per_producer=20,
        )
        records = run_simulation(cfg)

        # Both pods should be on host 0
        assert all(r.pod_id in (0, 1) for r in records)

        m = compute_metrics(records)
        # With 2 pods competing for 1 core, there must be CFS wait
        assert m["mean_cfs_wait"] > 0.0

    def test_pods_on_separate_hosts_no_cross_contention(self):
        """Pods on different hosts don't contend for each other's cores."""
        # 2 pods, 2 hosts with 1 core each — each pod gets its own core
        cfg = _pure_cpu_config(
            num_hosts=2, cores_per_host=1,
            num_pods=2, pod_cpu_cores=1.0, haskell_n=1,
            num_producers=2, requests_per_producer=20,
        )
        records = run_simulation(cfg)
        m = compute_metrics(records)

        # With 1 pod per 1-core host and N=1, each pod has exactly 1 cap
        # and 1 core — no CFS contention (cap serializes before core)
        assert m["mean_cfs_wait"] == 0.0, (
            f"1 pod per 1 core host should have 0 CFS wait, got {m['mean_cfs_wait']:.2f}"
        )


# =========================================================================
# 6. IO Preempts CFS Core Hold
# =========================================================================

class TestIOPreemptsCFS:
    """During IO, the host CPU core is released (not just the GHC cap)."""

    def test_io_releases_host_core(self):
        """With 1 host core, IO should free the core for another pod's CPU work.
        Compare: pure CPU (core held entire time) vs IO (core released during IO).
        With IO, total throughput should be better because the core is shared."""
        cfg_io = _io_config(
            num_hosts=1, cores_per_host=1,
            num_pods=2, pod_cpu_cores=1.0, haskell_n=1,
            num_producers=2, requests_per_producer=15,
            io_fraction=0.5, io_interleaves=3,
        )
        cfg_cpu = _pure_cpu_config(
            num_hosts=1, cores_per_host=1,
            num_pods=2, pod_cpu_cores=1.0, haskell_n=1,
            num_producers=2, requests_per_producer=15,
        )
        r_io = run_simulation(cfg_io)
        r_cpu = run_simulation(cfg_cpu)

        m_io = compute_metrics(r_io)
        m_cpu = compute_metrics(r_cpu)

        # The IO variant should have less CFS wait because the core is
        # released during IO phases, allowing the other pod to use it
        assert m_io["mean_cfs_wait"] < m_cpu["mean_cfs_wait"], (
            f"IO CFS wait ({m_io['mean_cfs_wait']:.1f}) should be less than "
            f"pure CPU CFS wait ({m_cpu['mean_cfs_wait']:.1f}) because IO frees the core"
        )

    def test_no_core_held_during_io_phase(self):
        """Verify that during an IO phase, the request does not hold a host core.
        We check this by seeing that CPU phases and CFS waits don't overlap with IO phases."""
        cfg = _io_config(
            num_hosts=1, cores_per_host=1,
            num_pods=1, pod_cpu_cores=1.0, haskell_n=1,
            num_producers=1, requests_per_producer=1,
            io_fraction=0.5, io_interleaves=2,
        )
        records = run_simulation(cfg)
        rec = records[0]

        # Extract phase boundaries
        cpu_intervals = [(s, e) for t, s, e in rec.phases if t == "cpu"]
        cfs_intervals = [(s, e) for t, s, e in rec.phases if t == "cfs_wait"]
        io_intervals = [(s, e) for t, s, e in rec.phases if t == "io"]

        # No CPU or CFS wait phase should overlap with any IO phase
        for io_s, io_e in io_intervals:
            for cpu_s, cpu_e in cpu_intervals + cfs_intervals:
                overlap = min(cpu_e, io_e) - max(cpu_s, io_s)
                assert overlap <= 0.001, (
                    f"CPU/CFS [{cpu_s},{cpu_e}] overlaps with IO [{io_s},{io_e}]"
                )


# =========================================================================
# 7. Phase Accounting
# =========================================================================

class TestPhaseAccounting:
    """All phase types are recorded correctly in RequestRecord."""

    def test_pure_cpu_phases(self):
        """Pure CPU request: should have wait + (optional cfs_wait) + cpu."""
        cfg = _pure_cpu_config(
            num_pods=1, num_producers=1, requests_per_producer=1,
        )
        records = run_simulation(cfg)
        rec = records[0]

        types = {p[0] for p in rec.phases}
        assert "cpu" in types
        assert "wait" in types
        assert "io" not in types

    def test_io_phases_present(self):
        """IO request should have wait, cpu, and io phases."""
        cfg = _io_config(
            num_pods=1, num_producers=1, requests_per_producer=1,
        )
        records = run_simulation(cfg)
        rec = records[0]

        types = {p[0] for p in rec.phases}
        assert "cpu" in types
        assert "io" in types
        assert "wait" in types

    def test_cfs_wait_phases_when_contended(self):
        """Under contention, cfs_wait phases should appear."""
        cfg = _pure_cpu_config(
            num_hosts=1, cores_per_host=1,
            num_pods=4, pod_cpu_cores=1.0, haskell_n=1,
            num_producers=4, requests_per_producer=5,
        )
        records = run_simulation(cfg)

        has_cfs_wait = any(
            p[0] == "cfs_wait" for r in records for p in r.phases
        )
        assert has_cfs_wait, "Expected cfs_wait phases under core contention"

    def test_phase_times_monotonic(self):
        """Phase start/end times should be non-decreasing within a request."""
        cfg = _io_config(
            num_pods=2, num_producers=4, requests_per_producer=20,
        )
        records = run_simulation(cfg)

        for rec in records:
            prev_end = rec.arrival_time
            for phase_type, start, end in rec.phases:
                assert start >= prev_end - 0.001, (
                    f"R{rec.request_id}: phase {phase_type} starts at {start} "
                    f"before prev end {prev_end}"
                )
                assert end >= start, (
                    f"R{rec.request_id}: phase {phase_type} ends before starts"
                )
                prev_end = end

    def test_total_time_equals_sum_of_phases(self):
        """total_time should equal arrival_time to end_time, which covers all phases."""
        cfg = _io_config(
            num_pods=2, num_producers=4, requests_per_producer=20,
            num_hosts=1, cores_per_host=2,  # some contention for cfs_wait phases
        )
        records = run_simulation(cfg)

        for rec in records:
            # Sum of all phase durations should equal end_time - arrival_time
            phase_sum = sum(e - s for _, s, e in rec.phases)
            total = rec.end_time - rec.arrival_time
            assert abs(phase_sum - total) < 0.01, (
                f"R{rec.request_id}: phase_sum={phase_sum:.3f} != total={total:.3f}"
            )

    def test_request_record_properties(self):
        """total_wait_time, total_cpu_time, total_io_time, total_cfs_wait_time."""
        rec = RequestRecord(0, 0, 0, "test", 100.0)
        rec.phases = [
            ("wait", 0, 10),
            ("cfs_wait", 10, 15),
            ("cpu", 15, 50),
            ("io", 50, 80),
            ("wait", 80, 85),
            ("cpu", 85, 100),
        ]
        assert rec.total_wait_time == 15.0   # 10 + 5
        assert rec.total_cfs_wait_time == 5.0
        assert rec.total_cpu_time == 50.0     # 35 + 15
        assert rec.total_io_time == 30.0


# =========================================================================
# 8. compute_metrics
# =========================================================================

class TestComputeMetrics:
    """compute_metrics returns all expected keys including mean_cfs_wait."""

    def test_all_metric_keys_present(self):
        cfg = _io_config(num_producers=2, requests_per_producer=10)
        records = run_simulation(cfg)
        m = compute_metrics(records)

        expected_keys = {
            "count", "mean", "median", "p50", "p90", "p95", "p99", "p999",
            "max", "std", "mean_wait", "mean_cfs_wait", "mean_cpu", "mean_io",
        }
        assert expected_keys.issubset(m.keys()), (
            f"Missing keys: {expected_keys - m.keys()}"
        )

    def test_empty_records(self):
        assert compute_metrics([]) == {}

    def test_mean_cfs_wait_nonnegative(self):
        cfg = _pure_cpu_config(num_producers=2, requests_per_producer=10)
        records = run_simulation(cfg)
        m = compute_metrics(records)
        assert m["mean_cfs_wait"] >= 0.0

    def test_count_matches_total_requests(self):
        cfg = _pure_cpu_config(num_producers=5, requests_per_producer=20)
        records = run_simulation(cfg)
        m = compute_metrics(records)
        assert m["count"] == 100


# =========================================================================
# 9. Integration: full end-to-end with all features active
# =========================================================================

class TestIntegration:
    """End-to-end tests combining multiple features."""

    def test_full_simulation_completes(self):
        """Default config should run to completion and produce correct count."""
        cfg = SimConfig()
        records = run_simulation(cfg)
        m = compute_metrics(records)
        assert m["count"] == cfg.total_requests

    def test_all_lb_strategies_run(self):
        """All three LB strategies should produce valid results."""
        for strategy in ["ROUND_ROBIN", "LEAST_CONN", "RANDOM"]:
            cfg = _pure_cpu_config(
                lb_strategy=strategy,
                num_producers=4, requests_per_producer=10,
            )
            records = run_simulation(cfg)
            m = compute_metrics(records)
            assert m["count"] == 40, f"{strategy} produced {m['count']} records"
            assert m["mean"] > 0

    def test_multi_host_pod_assignment(self):
        """Pods should be assigned to hosts round-robin."""
        cfg = _pure_cpu_config(num_hosts=3, num_pods=6)
        assignments = cfg.pod_host_assignment()
        # pod 0->host0, pod1->host1, pod2->host2, pod3->host0, ...
        assert assignments == [0, 1, 2, 0, 1, 2]

    def test_high_io_fraction_reduces_wait(self):
        """Higher IO fraction should reduce GHC cap wait time because
        IO releases the cap, allowing more concurrency per cap."""
        cfg_low_io = _io_config(
            io_fraction=0.1, num_pods=1, haskell_n=1,
            num_producers=8, requests_per_producer=20,
        )
        cfg_high_io = _io_config(
            io_fraction=0.8, num_pods=1, haskell_n=1,
            num_producers=8, requests_per_producer=20,
        )
        m_low = compute_metrics(run_simulation(cfg_low_io))
        m_high = compute_metrics(run_simulation(cfg_high_io))

        # More IO => cap is free more often => less waiting
        assert m_high["mean_wait"] < m_low["mean_wait"], (
            f"High IO wait ({m_high['mean_wait']:.1f}) should be less than "
            f"low IO wait ({m_low['mean_wait']:.1f})"
        )

    def test_deterministic_with_seed(self):
        """Same seed should produce identical results."""
        cfg = _io_config(
            num_producers=4, requests_per_producer=20, seed=123,
            num_hosts=2, cores_per_host=2,
        )
        r1 = run_simulation(cfg)
        r2 = run_simulation(cfg)

        assert len(r1) == len(r2)
        for a, b in zip(r1, r2):
            assert a.request_id == b.request_id
            assert abs(a.total_time - b.total_time) < 0.001

    def test_target_cpu_utilization_scales_cpu_time(self):
        """target_cpu_utilization < 1.0 should increase CPU time by 1/target."""
        cfg_100 = _pure_cpu_config(
            target_cpu_utilization=1.0,
            num_pods=1, num_producers=1, requests_per_producer=1,
        )
        cfg_50 = _pure_cpu_config(
            target_cpu_utilization=0.5,
            num_pods=1, num_producers=1, requests_per_producer=1,
        )
        r_100 = run_simulation(cfg_100)
        r_50 = run_simulation(cfg_50)

        cpu_100 = r_100[0].total_cpu_time
        cpu_50 = r_50[0].total_cpu_time

        # At 50% target util, CPU time should be 2x the 100% case
        assert abs(cpu_50 / cpu_100 - 2.0) < 0.01, (
            f"Expected 2x CPU time, got {cpu_50}/{cpu_100} = {cpu_50/cpu_100:.2f}"
        )
