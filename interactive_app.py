#!/usr/bin/env python3
"""
Interactive Haskell/K8s Request Flow Simulator
===============================================

Models the full request path:
  Load Generator -> Istio LB -> Pod (CFS) -> Haskell RTS (N caps) -> CPU/IO

Run with:  streamlit run interactive_app.py
"""

import dataclasses
import time
from collections import OrderedDict

import numpy as np
import pandas as pd
import streamlit as st

from sim_config import SimConfig, RequestTier
from sim_engine import run_simulation, compute_metrics
from sim_visualizations import (
    COLORS, create_architecture_diagram, create_cdf_chart,
    create_percentile_bars, create_histograms, create_request_waterfall,
    create_utilization_timeline, create_phase_gantt, create_comparison_chart,
    create_live_snapshot, create_live_animation, create_request_flow,
)

# =============================================================================
# Page Config & Styling
# =============================================================================

st.set_page_config(
    page_title="Haskell/K8s Request Flow Simulator",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }
    .stTabs [data-baseweb="tab-list"] { gap: 4px; }
    .stTabs [data-baseweb="tab"] { padding: 10px 20px; }
    div[data-testid="stMetricValue"] { font-size: 1.3rem; }
    .insight-box {
        background: rgba(41,128,185,0.15); border-left: 4px solid #2980b9;
        padding: 0.8rem 1rem; margin: 0.8rem 0; border-radius: 0 6px 6px 0;
        color: inherit;
    }
    .warning-box {
        background: rgba(231,76,60,0.13); border-left: 4px solid #e74c3c;
        padding: 0.8rem 1rem; margin: 0.8rem 0; border-radius: 0 6px 6px 0;
        color: inherit;
    }
    .success-box {
        background: rgba(39,174,96,0.13); border-left: 4px solid #27ae60;
        padding: 0.8rem 1rem; margin: 0.8rem 0; border-radius: 0 6px 6px 0;
        color: inherit;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# Cached simulation wrapper
# =============================================================================

@st.cache_data(show_spinner="Running simulation...")
def _run_cached(config_dict):
    """Run simulation with dict-based cache key (frozen dataclass -> dict)."""
    tiers = tuple(RequestTier(**t) for t in config_dict["tiers"])
    config = SimConfig(**{**{k: v for k, v in config_dict.items() if k != "tiers"},
                          "tiers": tiers})
    records = run_simulation(config)
    metrics = compute_metrics(records)
    return records, metrics


def run_cached(config: SimConfig):
    """Convenience: convert SimConfig to hashable dict for caching."""
    d = dataclasses.asdict(config)
    d["tiers"] = tuple(dataclasses.asdict(t) for t in config.tiers)
    return _run_cached(d)


# =============================================================================
# Header
# =============================================================================

st.markdown("# Haskell/K8s Request Flow Simulator")
st.caption("Model the full request path: Load Generator -> Istio LB -> Pod (CFS) -> "
           "Haskell RTS (N capabilities) -> CPU/IO phases")

with st.expander("What is this?", expanded=False):
    st.markdown("""
    **The architecture modeled:**
    ```
    Load Generator (M producers x R requests)
        |  round-robin
        v
    Istio Gateway LB
        |
        +-> Pod 1 -> Haskell RTS (N caps) -> CFS (pod_cores) -> Physical CPU
        +-> Pod 2 -> ...
        +-> Pod K -> ...
    ```

    **Key insights this simulator reveals:**
    - **Haskell -N=1** serializes CPU work. Only one green thread can execute CPU code at a time.
    - **IO releases the capability.** During async IO (DB calls, network), the GHC runtime
      frees the capability for other threads. High IO fraction reduces the N=1 bottleneck.
    - **CFS limits throughput.** If Haskell -N > pod CPU cores, Linux CFS throttles the threads.
      Effective workers per pod = `min(N, floor(pod_cores))`.
    - **Physical CPU contention is modeled dynamically.** Each host has a `simpy.Resource` with
      `cores_per_host` slots. CPU phases acquire a core; IO phases release it. When all cores
      are busy, requests wait (shown as "CFS Wait" in charts).

    Tune the parameters in the sidebar and explore the tabs to see the impact.
    """)


# =============================================================================
# Synced slider+textbox helper
# =============================================================================

def _make_sync(src, dst):
    """Factory for callback that copies one session-state key to another."""
    def _sync():
        st.session_state[dst] = st.session_state[src]
    return _sync


def _slider_with_input(label, min_val, max_val, default, step=1,
                       key="", help=None, fmt=None, container=None):
    """Render a slider + number_input side-by-side, kept in sync."""
    c = container or st.sidebar
    sk, nk = f"{key}_s", f"{key}_n"
    col1, col2 = c.columns([68, 32])
    kwargs = {"format": fmt} if fmt else {}
    col1.slider(label, min_val, max_val, default, step=step,
                key=sk, on_change=_make_sync(sk, nk), help=help)
    col2.number_input(label, min_value=min_val, max_value=max_val,
                      value=default, step=step, key=nk,
                      on_change=_make_sync(nk, sk),
                      label_visibility="collapsed", **kwargs)
    return st.session_state.get(sk, default)


# =============================================================================
# Sidebar — parameter controls
# =============================================================================

st.sidebar.markdown("## Request Tiers")
st.sidebar.caption("Each tier takes from the next. Last tier gets the remainder.")

num_tiers = st.sidebar.number_input("Number of tiers", 1, 5, 4)

TIER_DEFAULT_SVCS = [50, 75, 150, 200, 1000]
TIER_DEFAULT_PCTS = [50, 30, 10, 10, 0]

tier_pcts = []
tier_svcs = []
tier_io_overrides = []  # None = use global, float = per-tier override
used = 0

for i in range(num_tiers):
    default_svc = TIER_DEFAULT_SVCS[i] if i < len(TIER_DEFAULT_SVCS) else 100
    default_pct = TIER_DEFAULT_PCTS[i] if i < len(TIER_DEFAULT_PCTS) else 0
    is_last = (i == num_tiers - 1)
    remaining = 100 - used

    # Read current values from session state for the expander title
    cur_pct = st.session_state.get(f"tp_{i}_s", default_pct)
    cur_svc = st.session_state.get(f"ts_{i}_s", default_svc)
    cur_io_str = st.session_state.get(f"tio_{i}", "")
    if is_last and num_tiers > 1:
        label = f"Tier {i+1} — {remaining}%/{cur_svc}ms"
    else:
        label = f"Tier {i+1} — {cur_pct}%/{cur_svc}ms"
    if cur_io_str.strip():
        label += f" IO:{cur_io_str}%"

    with st.sidebar.expander(label, expanded=False):
        if num_tiers == 1:
            pct = 100
            st.markdown("**Percentage: 100%**")
        elif is_last:
            pct = remaining
            st.markdown(f"**Percentage: {pct}%** *(remainder)*")
        else:
            pct = _slider_with_input(
                "Percentage", 0, remaining, min(default_pct, remaining),
                step=1, key=f"tp_{i}", container=st,
            )

        tier_pcts.append(pct)
        used += pct

        svc = _slider_with_input(
            "Service time (ms)", 1, 10000, default_svc,
            step=1, key=f"ts_{i}", container=st,
        )
        tier_svcs.append(svc)

        # Per-tier IO fraction override (empty = use global)
        io_str = st.text_input(
            "IO % (empty = global)", value="", key=f"tio_{i}",
            help="Override IO fraction for this tier (0-90). Leave empty to use the global IO fraction.",
        )
        io_str = io_str.strip()
        if io_str:
            try:
                io_val = float(io_str)
                io_val = max(0.0, min(90.0, io_val))
                tier_io_overrides.append(io_val / 100.0)
            except ValueError:
                tier_io_overrides.append(None)
        else:
            tier_io_overrides.append(None)

tiers = tuple(
    RequestTier(f"Tier {i+1}", tier_pcts[i] / 100.0, float(tier_svcs[i]),
                io_fraction=tier_io_overrides[i])
    for i in range(num_tiers)
)

st.sidebar.markdown("---")
st.sidebar.markdown("## IO Model")
io_fraction_pct = _slider_with_input(
    "IO fraction (%)", 0, 90, 60, step=5, key="io_frac",
    help="Percentage of service time in IO. During IO, GHC releases the capability.",
)
io_fraction = io_fraction_pct / 100.0
io_interleaves = _slider_with_input(
    "IO interleaves", 0, 10, 5, step=1, key="io_il",
    help="Number of IO phases interleaved between CPU phases. "
         "E.g. 5 = CPU→IO→CPU→IO→CPU→IO→CPU→IO→CPU→IO→CPU (6 CPU, 5 IO).",
)
steal_overhead = _slider_with_input(
    "Steal overhead (ms)", 0.0, 1.0, 0.01, step=0.01, key="steal_oh",
    help="GHC work-stealing overhead per steal operation. When a capability goes idle "
         "and its queue is empty, it steals from another capability after this delay.",
    fmt="%.2f",
)
context_switch_interval = _slider_with_input(
    "Context switch (ms)", 0, 100, 20, step=5, key="cs_int",
    help="GHC -C flag: preempt the running green thread after this many ms "
         "so other threads on the same capability get a turn. "
         "Set to 0 to disable preemption (old behaviour).",
)

st.sidebar.markdown("---")
st.sidebar.markdown("## Infrastructure")
st.sidebar.caption("Physical hosts and pod configuration")
num_hosts = _slider_with_input("Physical hosts (nodes)", 1, 50, 10, key="hosts",
                               help="Number of physical machines in the cluster")
cores_per_host = _slider_with_input("Cores per host", 1, 64, 4, step=1, key="cph",
                                    help="CPU cores on each physical node")
total_physical_cores = num_hosts * cores_per_host
# Pod CPU options: 1, 2, 4, 8 capped at cores_per_host
pod_cpu_options = [c for c in [1, 2, 4, 8] if c <= cores_per_host]
if not pod_cpu_options:
    pod_cpu_options = [cores_per_host]

haskell_n_factor = _slider_with_input(
    "Haskell N factor", 1, 8, 1, step=1, key="n_factor",
    help="Multiplier for Haskell -N per pod.  N = factor x cores_per_pod. "
         "Factor 1 = one capability per core (default). "
         "Factor 2 = twice as many capabilities as cores, etc.",
)
target_cpu_utilization_pct = _slider_with_input(
    "Target CPU utilization (%)", 1, 100, 70, step=5, key="tcpu",
    help="Target pod CPU utilization (e.g. HPA target). At 70%, 30% of CPU is "
         "headroom for GC, sidecars, bursts. CPU work is slowed by 1/target.",
)
target_cpu_utilization = target_cpu_utilization_pct / 100.0
lb_strategy = st.sidebar.selectbox(
    "LB strategy (Istio)",
    ["LEAST_CONN", "ROUND_ROBIN", "RANDOM"],
    format_func=lambda x: {
        "ROUND_ROBIN": "Round Robin",
        "LEAST_CONN": "Least Connections",
        "RANDOM": "Random",
    }[x],
    help="Istio gateway load balancing algorithm. Least Connections routes to the pod "
         "with fewest in-flight requests.",
)

st.sidebar.markdown("---")
st.sidebar.markdown("## Load Generation")
st.sidebar.caption("Closed-loop: each producer waits for completion before sending next request.")
num_producers = _slider_with_input("Producers (parallel threads)", 1, 1000, 100, key="prod")
requests_per_producer = _slider_with_input("Requests per producer", 10, 1000, 200,
                                           step=10, key="rpp")

# =============================================================================
# Build configs and run simulations for each pod CPU option
# =============================================================================

all_configs = {}   # pod_cpu -> SimConfig
all_records = {}   # pod_cpu -> records
all_metrics = {}   # pod_cpu -> metrics

for _pcpu in pod_cpu_options:
    _num_pods = max(1, int(total_physical_cores / _pcpu))
    _haskell_n = max(1, _pcpu * haskell_n_factor)
    _cfg = SimConfig(
        tiers=tiers,
        io_fraction=io_fraction,
        io_interleaves=io_interleaves,
        num_hosts=num_hosts,
        cores_per_host=cores_per_host,
        pod_cpu_cores=float(_pcpu),
        haskell_n=_haskell_n,
        num_pods=_num_pods,
        target_cpu_utilization=target_cpu_utilization,
        steal_overhead_ms=steal_overhead,
        context_switch_interval_ms=float(context_switch_interval),
        lb_strategy=lb_strategy,
        num_producers=num_producers,
        requests_per_producer=requests_per_producer,
    )
    _r, _m = run_cached(_cfg)
    all_configs[_pcpu] = _cfg
    all_records[_pcpu] = _r
    all_metrics[_pcpu] = _m

# Use first option as the "primary" config for tabs that need a single config
config = all_configs[pod_cpu_options[0]]
records = all_records[pod_cpu_options[0]]
metrics = all_metrics[pod_cpu_options[0]]
avg_svc = config.avg_service_time_ms

# Derived info in sidebar
cpu_per_req = avg_svc * (1 - io_fraction)
effective_cpu_per_req = cpu_per_req / target_cpu_utilization

st.sidebar.markdown("---")
st.sidebar.markdown(
    f"**Avg service:** {avg_svc:.1f}ms "
    f"(CPU: {cpu_per_req:.1f}ms, IO: {avg_svc * io_fraction:.1f}ms)\n\n"
    f"**Effective CPU/req:** {effective_cpu_per_req:.1f}ms "
    f"(at {target_cpu_utilization:.0%} target)\n\n"
    f"**Physical cluster:** {num_hosts} hosts x {cores_per_host} cores "
    f"= {total_physical_cores} total\n\n"
    f"**Pod configs:** {', '.join(str(c) + '-core' for c in pod_cpu_options)}\n\n"
    f"**Concurrent producers:** {num_producers}\n\n"
    f"**Total requests:** {config.total_requests:,}"
)

# =============================================================================
# Results at a glance — bordered table across all pod CPU options
# =============================================================================

st.markdown("---")

_table_rows = []
for _pcpu in pod_cpu_options:
    _cfg = all_configs[_pcpu]
    _m = all_metrics[_pcpu]
    if _m:
        _table_rows.append({
            "Cores/Pod": _pcpu,
            "Pods": _cfg.num_pods,
            "N": _cfg.haskell_n,
            "Requests": f"{_m['count']:,}",
            "Mean": f"{_m['mean']:.0f}ms",
            "P50": f"{_m['p50']:.0f}ms",
            "P90": f"{_m['p90']:.0f}ms",
            "P95": f"{_m['p95']:.0f}ms",
            "P99": f"{_m['p99']:.0f}ms",
            "Mean Wait": f"{_m['mean_wait']:.1f}ms",
            "CFS Wait": f"{_m.get('mean_cfs_wait', 0):.1f}ms",
        })

if _table_rows:
    st.markdown(
        pd.DataFrame(_table_rows)
        .to_html(index=False, border=1, classes="dataframe"),
        unsafe_allow_html=True,
    )


# =============================================================================
# Tabs
# =============================================================================

tab1, tab2, tab3, tab4, tab5, tab6, tab6b, tab7, tab8 = st.tabs([
    "Architecture", "Latency Analysis", "Request Waterfall",
    "Resource Utilization", "Phase Gantt", "Live View", "Request Flow",
    "Comparison Mode", "Raw Data",
])


# -- TAB 1: Architecture Diagram ------------------------------------------------

with tab1:
    st.markdown("""
    ### System Architecture

    This diagram shows the layered architecture being simulated.
    Each pod has **effective workers = min(Haskell N, floor(pod CPU cores))**,
    which is the concurrency bottleneck for CPU-bound work.
    """)
    fig_arch = create_architecture_diagram(config)
    st.plotly_chart(fig_arch, width="stretch")

    n_io = config.io_interleaves
    n_cpu = n_io + 1 if config.io_fraction > 0 and n_io > 0 else 1
    st.markdown(f"""
    ### Request Lifecycle

    Each request goes through **{n_cpu} CPU phases** interleaved with
    **{n_io} IO phases** inside a pod:

    `CPU → IO → CPU → IO → ... → CPU`  ({n_cpu} CPU, {n_io} IO)

    During each IO phase, the **GHC capability is released**, allowing other
    requests to use the worker. With high IO fraction and more interleaves,
    even N=1 can handle many concurrent requests efficiently.
    """)


# -- TAB 2: Latency Analysis ---------------------------------------------------

with tab2:
    st.markdown("""
    ### Response Time Analysis

    The CDF shows what fraction of requests completed within a given time.
    The further left the curve, the better.
    """)

    scenarios_cdf = {"Current config": (records, COLORS[0])}
    fig_cdf = create_cdf_chart(scenarios_cdf)
    st.plotly_chart(fig_cdf, width="stretch")

    st.markdown("### Percentile Breakdown")
    fig_bars = create_percentile_bars({"Current config": (metrics, COLORS[0])})
    st.plotly_chart(fig_bars, width="stretch")

    st.markdown("### Response Time Distribution")
    fig_hist = create_histograms({"Current config": (records, COLORS[0])})
    st.plotly_chart(fig_hist, width="stretch")

    # Phase breakdown
    st.markdown("### Time Breakdown by Phase")
    if metrics:
        cpu_time = avg_svc * (1 - io_fraction) / target_cpu_utilization
        io_time = avg_svc * io_fraction
        cfs_wait = metrics.get('mean_cfs_wait', 0)
        phase_data = pd.DataFrame([
            {"Phase": "CPU (effective)", "Time (ms)": f"{cpu_time:.1f}",
             "Note": f"Scaled by 1/{target_cpu_utilization:.0%} target utilization"},
            {"Phase": "IO", "Time (ms)": f"{io_time:.1f}",
             "Note": "Worker released during IO"},
            {"Phase": "Wait (GHC cap)", "Time (ms)": f"{metrics['mean_wait']:.1f}",
             "Note": "Time waiting for a GHC capability slot"},
            {"Phase": "Wait (CFS)", "Time (ms)": f"{cfs_wait:.1f}",
             "Note": "Time waiting for a physical CPU core on the host"},
            {"Phase": "Total (mean)", "Time (ms)": f"{metrics['mean']:.1f}",
             "Note": "End-to-end response time"},
        ])
        st.dataframe(phase_data, width="stretch", hide_index=True)


# -- TAB 3: Request Waterfall ---------------------------------------------------

with tab3:
    st.markdown("""
    ### Request Flow Waterfall

    Each row is one request. The colored segments show each phase:
    - **Orange**: Waiting for a worker slot (queued)
    - **Blue**: CPU Phase 1 (pre-IO compute)
    - **Gray**: IO Phase (worker released)
    - **Green**: CPU Phase 2 (post-IO compute)

    Long orange bars mean the workers are saturated. If IO fraction > 0, you'll see
    gray IO segments where the worker is freed for other requests.
    """)

    if records:
        # Time window selector
        all_arrivals = [r.arrival_time for r in records]
        t_min_arr = min(all_arrivals)
        t_max_arr = max(all_arrivals)
        t_range = t_max_arr - t_min_arr

        wf_start = st.slider(
            "Window start (ms)", float(t_min_arr), float(t_max_arr),
            float(t_min_arr + t_range * 0.3), step=max(1.0, t_range / 100),
            key="wf_start",
        )
        wf_window = st.slider(
            "Window size (ms)", 100.0, max(500.0, t_range * 0.3),
            min(2000.0, t_range * 0.1), step=100.0,
            key="wf_window",
        )
        max_req = st.slider("Max requests to show", 10, 100, 40, key="wf_max")

        fig_wf = create_request_waterfall(
            records, max_requests=max_req,
            time_window=(wf_start, wf_start + wf_window),
        )
        st.plotly_chart(fig_wf, width="stretch")

        st.markdown("""
        <div class="insight-box">
        Look for patterns: Are wait times (orange) concentrated on certain pods?
        Do heavy requests (longer total bars) cause cascading waits for subsequent requests?
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("No records to display.")


# -- TAB 4: Resource Utilization ------------------------------------------------

with tab4:
    st.markdown(f"""
    ### Worker Slot Utilization Over Time

    Each chart shows one pod's worker slot usage. The blue area is CPU-active workers,
    gray is IO in-flight requests, and red is requests waiting in queue.

    The dashed line shows the worker capacity ({config.effective_workers} per pod).
    When the blue area reaches this line, new CPU work must wait.
    """)

    if records:
        max_pods_util = st.slider("Pods to show", 1, min(config.num_pods, 8),
                                   min(config.num_pods, 4), key="util_pods")
        fig_util = create_utilization_timeline(records, config, max_pods=max_pods_util)
        st.plotly_chart(fig_util, width="stretch")
    else:
        st.info("No records to display.")


# -- TAB 5: Phase Gantt ---------------------------------------------------------

with tab5:
    st.markdown("""
    ### Phase-Aware Gantt Chart

    Each pod is a lane. Blue blocks are CPU Phase 1, green blocks are CPU Phase 2.
    Gaps between them represent IO time (worker was released).
    Orange blocks show wait time before getting a worker.

    **What to notice:** With N=1, you'll see only one block per pod at a time.
    With higher N, blocks overlap. With IO, you'll see gaps where the worker was freed.
    """)

    if records:
        all_times = [r.arrival_time for r in records] + [r.end_time for r in records]
        t_min_g, t_max_g = min(all_times), max(all_times)
        t_range_g = t_max_g - t_min_g

        gantt_start = st.slider(
            "Window start (ms)", float(t_min_g), float(t_max_g),
            float(t_min_g + t_range_g * 0.3), step=max(1.0, t_range_g / 100),
            key="gantt_start",
        )
        gantt_window = st.slider(
            "Window size (ms)", 100.0, max(500.0, t_range_g * 0.2),
            min(2000.0, t_range_g * 0.05), step=100.0,
            key="gantt_window",
        )
        gantt_pods = st.slider("Pods to show", 1, min(config.num_pods, 8),
                                min(config.num_pods, 4), key="gantt_pods")

        fig_gantt = create_phase_gantt(
            records, config,
            time_window=(gantt_start, gantt_start + gantt_window),
            max_pods=gantt_pods,
        )
        st.plotly_chart(fig_gantt, width="stretch")
    else:
        st.info("No records to display.")


# -- TAB 6: Live View -----------------------------------------------------------

with tab6:
    st.markdown("### Animated Live View")
    st.markdown(
        "Watch requests flow through pods over time. "
        "Use the **Play/Pause** button and the scrub slider on the chart.\n\n"
        "- **CPU** (blue): executing code, holding a GHC cap + host core\n"
        "- **IO (no core held)** (gray): doing async IO; cap and core are released\n"
        "- **Wait (cap)** (orange): queued for a GHC capability\n"
        "- **Wait (CFS)** (red): has a cap, waiting for a physical CPU core"
    )

    # Configuration selector
    _live_labels = [
        f"{pcpu}-core pod  |  {all_configs[pcpu].num_pods} pods  |  N={all_configs[pcpu].haskell_n}"
        for pcpu in pod_cpu_options
    ]
    _live_sel_idx = 0
    if len(pod_cpu_options) > 1:
        _live_sel_idx = st.radio(
            "Configuration", range(len(pod_cpu_options)),
            format_func=lambda i: _live_labels[i],
            horizontal=True, key="live_cfg",
        )
    _live_pcpu = pod_cpu_options[_live_sel_idx]
    _live_config = all_configs[_live_pcpu]
    _live_records = all_records[_live_pcpu]
    _live_metrics = all_metrics[_live_pcpu]

    st.caption(
        f"**{_live_pcpu}-core pods** "
        f"| {_live_config.num_pods} pods "
        f"| N={_live_config.haskell_n} "
        f"| {_live_config.effective_workers} effective workers/pod "
        f"| overcommit: {_live_config.max_overcommit:.2f}x"
    )

    if _live_records:
        num_frames = st.slider(
            "Animation resolution (frames)", 50, 300, 150,
            step=10, key="live_frames",
            help="More frames = smoother animation but slower to build.",
        )

        with st.spinner("Building animation frames..."):
            fig_anim = create_live_animation(_live_records, _live_config,
                                             num_frames=num_frames)
        st.plotly_chart(fig_anim, use_container_width=True)

        # Manual scrub in expander for precise inspection
        with st.expander("Manual Scrub (single snapshot)", expanded=False):
            t_max = max(r.end_time for r in _live_records)
            _step = max(1.0, float(t_max / 500))
            _default_t = float(t_max * 0.5)
            _sc, _nc = st.columns([68, 32])
            _sc.slider(
                "Simulation time (ms)", 0.0, float(t_max), _default_t,
                step=_step, key="live_t_s",
                on_change=_make_sync("live_t_s", "live_t_n"),
            )
            _nc.number_input(
                "Simulation time (ms)", min_value=0.0, max_value=float(t_max),
                value=_default_t, step=_step, key="live_t_n",
                on_change=_make_sync("live_t_n", "live_t_s"),
                label_visibility="collapsed",
            )
            t_cursor = st.session_state.get("live_t_s", _default_t)

            fig_live = create_live_snapshot(_live_records, _live_config, t_cursor)
            fig_live.update_layout(title_text=f"t = {t_cursor:.0f} ms")
            st.plotly_chart(fig_live, use_container_width=True)

            completed = [r for r in _live_records if r.end_time <= t_cursor]
            in_flight = [r for r in _live_records
                         if r.arrival_time <= t_cursor < r.end_time]
            not_started = [r for r in _live_records if r.arrival_time > t_cursor]

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Completed", len(completed))
            c2.metric("In-flight", len(in_flight))
            c3.metric("Not started", len(not_started))
            if completed:
                avg_lat = sum(r.total_time for r in completed) / len(completed)
                c4.metric("Mean latency", f"{avg_lat:.0f}ms")
            else:
                c4.metric("Mean latency", "\u2014")
    else:
        st.info("No records to display.")


# -- TAB 6b: Request Flow (Sankey) -----------------------------------------------

with tab6b:
    st.markdown("### Request Flow Pipeline")
    st.markdown(
        "Top-to-bottom Sankey showing the full per-pod pipeline at a given instant. "
        "Flow naturally thins at each layer — the drop-off reveals bottlenecks.\n\n"
        "**Producers** → **Istio Gateway** → **Pod 0..K** → "
        "**Haskell N caps** → **Pod CPU cores** → **Physical cores** → **Completed**\n\n"
        "Requests *waiting for a cap* or *doing IO* stay at the Pod layer "
        "(shown in the node label) and don't flow deeper."
    )

    # Configuration selector (same pattern as Live View)
    _flow_labels = [
        f"{pcpu}-core pod  |  {all_configs[pcpu].num_pods} pods  |  N={all_configs[pcpu].haskell_n}"
        for pcpu in pod_cpu_options
    ]
    _flow_sel_idx = 0
    if len(pod_cpu_options) > 1:
        _flow_sel_idx = st.radio(
            "Configuration", range(len(pod_cpu_options)),
            format_func=lambda i: _flow_labels[i],
            horizontal=True, key="flow_cfg",
        )
    _flow_pcpu = pod_cpu_options[_flow_sel_idx]
    _flow_config = all_configs[_flow_pcpu]
    _flow_records = all_records[_flow_pcpu]

    _flow_max_pods = st.slider(
        "Pods to show", 1, min(_flow_config.num_pods, 8),
        min(_flow_config.num_pods, 5), key="flow_pods",
    )

    if _flow_records:
        _flow_t_max = max(r.end_time for r in _flow_records)
        _flow_num_steps = 150
        _flow_step = max(1.0, float(_flow_t_max / _flow_num_steps))

        # Initialise playback state
        if "flow_playing" not in st.session_state:
            st.session_state["flow_playing"] = False
        if "flow_t_s" not in st.session_state:
            st.session_state["flow_t_s"] = 0.0
            st.session_state["flow_t_n"] = 0.0

        # Auto-advance BEFORE widget instantiation (Streamlit requires
        # session_state writes to happen before the keyed widget is created).
        _flow_needs_rerun = False
        if st.session_state["flow_playing"]:
            _speed_mult = {"0.5x": 0.5, "1x": 1.0, "2x": 2.0, "4x": 4.0}.get(
                st.session_state.get("flow_speed", "1x"), 1.0)
            _cur = st.session_state.get("flow_t_s", 0.0)
            _next_t = _cur + _flow_step * _speed_mult
            if _next_t >= _flow_t_max:
                st.session_state["flow_playing"] = False
                st.session_state["flow_t_s"] = float(_flow_t_max)
                st.session_state["flow_t_n"] = float(_flow_t_max)
            else:
                st.session_state["flow_t_s"] = _next_t
                st.session_state["flow_t_n"] = _next_t
            _flow_needs_rerun = True

        # Play / Pause / Reset buttons
        _bp, _bs, _br, _ = st.columns([1, 1, 1, 7])
        with _bp:
            if st.session_state["flow_playing"]:
                if st.button("\u23f8 Pause", key="flow_pause"):
                    st.session_state["flow_playing"] = False
            else:
                if st.button("\u25b6 Play", key="flow_play"):
                    st.session_state["flow_playing"] = True
                    st.rerun()
        with _bs:
            st.selectbox(
                "Speed", ["0.5x", "1x", "2x", "4x"],
                index=1, key="flow_speed", label_visibility="collapsed",
            )
        with _br:
            if st.button("\u23ee Reset", key="flow_reset"):
                st.session_state["flow_playing"] = False
                st.session_state["flow_t_s"] = 0.0
                st.session_state["flow_t_n"] = 0.0
                st.rerun()

        # Slider + number input
        _fc, _fn = st.columns([68, 32])
        _fc.slider(
            "Simulation time (ms)", 0.0, float(_flow_t_max), 0.0,
            step=_flow_step, key="flow_t_s",
            on_change=_make_sync("flow_t_s", "flow_t_n"),
        )
        _fn.number_input(
            "Simulation time (ms)", min_value=0.0, max_value=float(_flow_t_max),
            value=0.0, step=_flow_step, key="flow_t_n",
            on_change=_make_sync("flow_t_n", "flow_t_s"),
            label_visibility="collapsed",
        )
        _flow_t = st.session_state.get("flow_t_s", 0.0)

        fig_flow = create_request_flow(_flow_records, _flow_config, _flow_t,
                                       max_pods=_flow_max_pods)
        st.plotly_chart(fig_flow, use_container_width=True)

        # Summary metrics
        _f_completed = [r for r in _flow_records if r.end_time <= _flow_t]
        _f_inflight = [r for r in _flow_records
                       if r.arrival_time <= _flow_t < r.end_time]
        fc1, fc2, fc3, fc4 = st.columns(4)
        fc1.metric("Completed", len(_f_completed))
        fc2.metric("In-flight", len(_f_inflight))
        fc3.metric("Total requests", len(_flow_records))
        if _f_completed:
            _f_avg = sum(r.total_time for r in _f_completed) / len(_f_completed)
            fc4.metric("Mean latency", f"{_f_avg:.0f}ms")
        else:
            fc4.metric("Mean latency", "\u2014")

        # Schedule next frame after rendering
        if _flow_needs_rerun:
            time.sleep(0.12)
            st.rerun()
    else:
        st.info("No records to display.")


# -- TAB 7: Comparison Mode -----------------------------------------------------

with tab7:
    st.markdown("""
    ### Sweep One Parameter

    Hold all other parameters fixed and vary one dimension to see its effect
    on latency percentiles. This helps answer questions like:
    - *"What -N value do I need?"*
    - *"How much does IO fraction help with N=1?"*
    - *"At what point does adding pods stop helping?"*
    """)

    sweep_dim = st.selectbox("Dimension to sweep", [
        "io_fraction",
        "io_interleaves", "num_producers", "lb_strategy",
    ], format_func=lambda x: {
        "io_fraction": "IO Fraction",
        "io_interleaves": "IO Interleaves",
        "num_producers": "Number of Producers",
        "lb_strategy": "LB Strategy",
    }[x])

    sweep_ranges = {
        "io_fraction": [0.0, 0.1, 0.2, 0.3, 0.5, 0.7],
        "io_interleaves": [0, 1, 2, 5, 10],
        "num_producers": [10, 50, 100, 200, 500],
        "lb_strategy": ["ROUND_ROBIN", "LEAST_CONN", "RANDOM"],
    }

    values = sweep_ranges[sweep_dim]
    st.caption(f"Will run {len(values)} simulations: {sweep_dim} = {values}")

    if st.button("Run Comparison", type="primary"):
        metrics_by_value = {}
        progress = st.progress(0)
        for i, val in enumerate(values):
            sweep_config = dataclasses.replace(config, **{sweep_dim: val})
            _, m = run_cached(sweep_config)
            metrics_by_value[val] = m
            progress.progress((i + 1) / len(values))
        st.session_state["_comp_results"] = (sweep_dim, values, metrics_by_value)

    if "_comp_results" in st.session_state:
        _cdim, _cvals, _cmetrics = st.session_state["_comp_results"]
        fig_comp = create_comparison_chart(
            _cdim, _cvals, _cmetrics,
            highlight_metrics=["p50", "p90", "p99", "p999", "mean_wait"],
        )
        st.plotly_chart(fig_comp, width="stretch")

        comp_rows = []
        for val in _cvals:
            m = _cmetrics[val]
            if m:
                comp_rows.append({
                    _cdim: val, "P50": f"{m['p50']:.0f}",
                    "P90": f"{m['p90']:.0f}", "P99": f"{m['p99']:.0f}",
                    "P99.9": f"{m['p999']:.0f}", "Mean Wait": f"{m['mean_wait']:.0f}",
                    "Requests": m['count'],
                })
        if comp_rows:
            st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)


# -- TAB 8: Raw Data -----------------------------------------------------------

with tab8:
    st.markdown("### Full Results")

    if metrics:
        raw_rows = [{
            "Metric": k, "Value": f"{v:.2f}" if isinstance(v, float) else str(v)
        } for k, v in metrics.items()]
        st.dataframe(pd.DataFrame(raw_rows), width="stretch", hide_index=True)

    st.markdown("### Configuration")
    config_rows = [
        {"Parameter": "Request Tiers", "Value": ", ".join(
            f"{t.name} ({t.percentage:.0%} @ {t.service_time_ms:.0f}ms)" for t in config.tiers)},
        {"Parameter": "IO Fraction", "Value": f"{config.io_fraction:.0%}"},
        {"Parameter": "IO Interleaves", "Value": f"{config.io_interleaves} ({config.io_interleaves + 1} CPU, {config.io_interleaves} IO phases)"},
        {"Parameter": "Steal Overhead", "Value": f"{config.steal_overhead_ms:.2f}ms"},
        {"Parameter": "Physical Hosts", "Value": f"{config.num_hosts} x {config.cores_per_host} cores = {config.total_physical_cores} total"},
        {"Parameter": "Pod CPU Cores", "Value": str(config.pod_cpu_cores)},
        {"Parameter": "Haskell -N", "Value": str(config.haskell_n)},
        {"Parameter": "Num Pods", "Value": str(config.num_pods)},
        {"Parameter": "LB Strategy", "Value": config.lb_strategy},
        {"Parameter": "Target CPU Utilization", "Value": f"{config.target_cpu_utilization:.0%}"},
        {"Parameter": "Effective Workers/Pod", "Value": str(config.effective_workers)},
        {"Parameter": "Max Overcommit", "Value": f"{config.max_overcommit:.2f}x"},
        {"Parameter": "Producers", "Value": str(config.num_producers)},
        {"Parameter": "Requests/Producer", "Value": str(config.requests_per_producer)},
        {"Parameter": "Total Requests", "Value": str(config.total_requests)},
    ]
    st.dataframe(pd.DataFrame(config_rows), width="stretch", hide_index=True)

    # Per-tier breakdown
    st.markdown("### Per-Tier Statistics")
    tier_rows = []
    for tier in config.tiers:
        tier_recs = [r for r in records if r.tier_name == tier.name]
        if tier_recs:
            t_times = np.array([r.total_time for r in tier_recs])
            t_waits = np.array([r.total_wait_time for r in tier_recs])
            tier_rows.append({
                "Tier": tier.name,
                "Count": len(tier_recs),
                "Service Time": f"{tier.service_time_ms:.0f}ms",
                "Mean Total": f"{np.mean(t_times):.1f}ms",
                "P99 Total": f"{np.percentile(t_times, 99):.1f}ms",
                "Mean Wait": f"{np.mean(t_waits):.1f}ms",
            })
    if tier_rows:
        st.dataframe(pd.DataFrame(tier_rows), width="stretch", hide_index=True)

    # Copyable JSON with all settings + results
    st.markdown("### JSON (copy-paste)")
    import json
    json_blob = {
        "config": {
            "tiers": [
                {"name": t.name, "percentage": t.percentage,
                 "service_time_ms": t.service_time_ms,
                 "io_fraction": t.io_fraction}
                for t in config.tiers
            ],
            "io_fraction": config.io_fraction,
            "io_interleaves": config.io_interleaves,
            "steal_overhead_ms": config.steal_overhead_ms,
            "num_hosts": config.num_hosts,
            "cores_per_host": config.cores_per_host,
            "pod_cpu_cores": config.pod_cpu_cores,
            "haskell_n": config.haskell_n,
            "num_pods": config.num_pods,
            "target_cpu_utilization": config.target_cpu_utilization,
            "lb_strategy": config.lb_strategy,
            "num_producers": config.num_producers,
            "requests_per_producer": config.requests_per_producer,
            "seed": config.seed,
            "effective_workers": config.effective_workers,
            "max_overcommit": config.max_overcommit,
            "total_requests": config.total_requests,
        },
        "metrics": metrics if metrics else {},
        "all_configs": {
            str(pcpu): {
                "cores_per_pod": pcpu,
                "num_pods": all_configs[pcpu].num_pods,
                "haskell_n": all_configs[pcpu].haskell_n,
                "metrics": all_metrics[pcpu] if all_metrics[pcpu] else {},
            }
            for pcpu in pod_cpu_options
        },
    }
    st.code(json.dumps(json_blob, indent=2), language="json")


# =============================================================================
# Footer
# =============================================================================

st.markdown("---")
st.markdown("""
<div style="color:#888; font-size:0.85em;">
    Built with <strong>SimPy</strong> (discrete event simulation) &bull;
    <strong>Plotly</strong> (interactive charts) &bull;
    <strong>Streamlit</strong><br>
    Model: Istio LB &rarr; Pod (CFS) &rarr; Haskell RTS (N caps) &rarr; CPU/IO phases
</div>
""", unsafe_allow_html=True)
