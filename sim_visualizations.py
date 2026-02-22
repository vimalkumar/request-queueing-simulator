"""
Plotly visualization functions for the enhanced queuing simulator.

All functions return go.Figure objects ready for st.plotly_chart() or fig.show().
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sim_config import SimConfig
from sim_engine import RequestRecord


COLORS = [
    "#e74c3c", "#f39c12", "#27ae60", "#2980b9",
    "#9b59b6", "#1abc9c", "#e67e22", "#34495e",
]

PHASE_COLORS = {
    "wait": "#f39c12",  # orange
    "cpu":  "#2980b9",  # blue
    "io":   "#95a5a6",  # gray
}


def hex_to_rgba(hex_color: str, alpha: float = 0.3) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2],16)},{int(h[2:4],16)},{int(h[4:6],16)},{alpha})"


# ---------------------------------------------------------------------------
# Architecture Diagram
# ---------------------------------------------------------------------------

def create_architecture_diagram(config: SimConfig) -> go.Figure:
    """Static layered architecture diagram with annotated parameters."""
    fig = go.Figure()
    fig.update_layout(
        xaxis=dict(visible=False, range=[-1, 11], fixedrange=True),
        yaxis=dict(visible=False, range=[0, 9], fixedrange=True),
        height=420, plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False,
    )

    def _box(x0, y0, x1, y1, color, border="black"):
        fig.add_shape(type="rect", x0=x0, y0=y0, x1=x1, y1=y1,
                      fillcolor=color, line=dict(color=border, width=1.5))

    def _label(x, y, text, size=11, color="black", bold=False):
        t = f"<b>{text}</b>" if bold else text
        fig.add_annotation(x=x, y=y, text=t, showarrow=False,
                           font=dict(size=size, color=color))

    def _arrow(x0, y0, x1, y1):
        fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0,
                           xref="x", yref="y", axref="x", ayref="y",
                           arrowhead=2, arrowsize=1.5, arrowwidth=2,
                           arrowcolor="#555", showarrow=True)

    # Layer 1: Load Generator
    _box(2.5, 7.6, 7.5, 8.5, "#fff3cd", "#856404")
    _label(5, 8.05,
           f"Load Generator: {config.num_producers} producers x "
           f"{config.requests_per_producer} req "
           f"(closed-loop)", size=10, bold=True)
    _arrow(5, 7.6, 5, 7.1)

    # Layer 2: Istio Gateway
    _box(3, 6.3, 7, 7.1, "#d1ecf1", "#0c5460")
    lb_label = {"ROUND_ROBIN": "Round Robin", "LEAST_CONN": "Least Conn",
                "RANDOM": "Random"}.get(config.lb_strategy, config.lb_strategy)
    _label(5, 6.7, f"Istio Gateway — {lb_label} LB", size=10, bold=True)

    # Layer 3: Pods
    max_show = min(config.num_pods, 5)
    pod_w = min(1.8, 9.0 / max_show)
    gap = (10 - max_show * pod_w) / (max_show + 1)

    for i in range(max_show):
        x_left = gap + i * (pod_w + gap)
        x_right = x_left + pod_w
        x_mid = (x_left + x_right) / 2

        # Arrow from LB
        _arrow(x_mid, 6.3, x_mid, 5.85)

        # Pod container
        _box(x_left, 1.5, x_right, 5.8, "#f8f9fa", "#6c757d")
        _label(x_mid, 5.5, f"Pod {i+1}", size=9, bold=True)

        # Haskell RTS
        _box(x_left + 0.1, 4.0, x_right - 0.1, 5.1, "#d4edda", "#155724")
        _label(x_mid, 4.75, "Haskell RTS", size=8, bold=True)
        _label(x_mid, 4.35, f"N={config.haskell_n} caps", size=8, color="#155724")

        # CFS / CPU
        _box(x_left + 0.1, 2.5, x_right - 0.1, 3.6, "#cce5ff", "#004085")
        _label(x_mid, 3.25, "Linux CFS", size=8, bold=True)
        _label(x_mid, 2.85, f"{config.pod_cpu_cores} CPU cores", size=8, color="#004085")

        # Effective workers callout
        _label(x_mid, 1.9,
               f"eff. workers: {config.effective_workers}",
               size=8, color="#c0392b", bold=True)

    if config.num_pods > max_show:
        _label(9.5, 3.5, f"...+{config.num_pods - max_show} more pods",
               size=9, color="#6c757d")

    # Physical hosts bar
    _box(0.5, 0.3, 9.5, 1.1, "#f5c6cb", "#721c24")
    _label(5, 0.7,
           f"Physical Cluster: {config.num_hosts} hosts x {config.cores_per_host} cores "
           f"= {config.total_physical_cores} total   "
           f"(max overcommit: {config.max_overcommit:.2f}x)",
           size=10, bold=True, color="#721c24")

    return fig


# ---------------------------------------------------------------------------
# CDF Chart
# ---------------------------------------------------------------------------

def create_cdf_chart(
    scenarios: Dict[str, Tuple[List[RequestRecord], str]],
) -> go.Figure:
    """CDF and tail zoom as two subplots. scenarios = {name: (records, color)}."""
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=["Full CDF", "Tail Zoom (P90+)"])

    for name, (records, color) in scenarios.items():
        times = np.sort([r.total_time for r in records])
        cdf = np.arange(1, len(times) + 1) / len(times)
        step = max(1, len(times) // 2000)

        # Full CDF
        fig.add_trace(go.Scatter(
            x=times[::step], y=cdf[::step], mode="lines", name=name,
            line=dict(color=color, width=2.5),
            hovertemplate="Response: %{x:.1f}ms<br>Percentile: %{y:.4f}<extra></extra>",
        ), row=1, col=1)

        # Tail
        mask = cdf >= 0.90
        step_t = max(1, mask.sum() // 1000)
        fig.add_trace(go.Scatter(
            x=times[mask][::step_t], y=cdf[mask][::step_t], mode="lines",
            name=name, line=dict(color=color, width=2.5), showlegend=False,
            hovertemplate="Response: %{x:.1f}ms<br>Percentile: %{y:.5f}<extra></extra>",
        ), row=1, col=2)

    for p, lbl in [(0.90, "P90"), (0.99, "P99"), (0.999, "P99.9")]:
        for col in [1, 2]:
            fig.add_hline(y=p, line_dash="dot", line_color="gray",
                          opacity=0.4, annotation_text=lbl,
                          annotation_position="top left", row=1, col=col)

    fig.update_layout(height=450, hovermode="x unified",
                      legend=dict(yanchor="bottom", y=0.01, xanchor="left", x=0.01))
    fig.update_xaxes(title_text="Response Time (ms)")
    fig.update_yaxes(title_text="Cumulative Probability", row=1, col=1)
    fig.update_yaxes(range=[0.90, 1.002], row=1, col=2)
    return fig


# ---------------------------------------------------------------------------
# Percentile Bars
# ---------------------------------------------------------------------------

def create_percentile_bars(
    scenarios: Dict[str, Tuple[dict, str]],
) -> go.Figure:
    """Grouped bar chart. scenarios = {name: (metrics_dict, color)}."""
    pct_labels = ["P50", "P90", "P95", "P99", "P99.9"]
    pct_keys = ["p50", "p90", "p95", "p99", "p999"]

    fig = go.Figure()
    for name, (metrics, color) in scenarios.items():
        vals = [metrics[k] for k in pct_keys]
        fig.add_trace(go.Bar(
            x=pct_labels, y=vals, name=name, marker_color=color, opacity=0.85,
            text=[f"{v:.0f}" for v in vals], textposition="outside",
            hovertemplate="%{x}: %{y:.1f}ms<extra></extra>",
        ))

    fig.update_layout(barmode="group", yaxis_title="Response Time (ms)",
                      height=420,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02))
    return fig


# ---------------------------------------------------------------------------
# Histograms
# ---------------------------------------------------------------------------

def create_histograms(
    scenarios: Dict[str, Tuple[List[RequestRecord], str]],
) -> go.Figure:
    """Side-by-side histograms. scenarios = {name: (records, color)}."""
    names = list(scenarios.keys())
    fig = make_subplots(rows=1, cols=len(names), subplot_titles=names,
                        shared_yaxes=True)

    for i, (name, (records, color)) in enumerate(scenarios.items()):
        times = np.array([r.total_time for r in records])
        clip = np.percentile(times, 99.5)
        fig.add_trace(go.Histogram(
            x=times[times <= clip], nbinsx=80, name=name,
            marker_color=color, opacity=0.75,
            hovertemplate="Range: %{x:.0f}ms<br>Count: %{y}<extra></extra>",
        ), row=1, col=i + 1)

        p99 = np.percentile(times, 99)
        fig.add_vline(x=p99, line_dash="dash", line_color="black",
                      annotation_text=f"P99={p99:.0f}", row=1, col=i + 1)

    fig.update_layout(height=380, showlegend=False)
    fig.update_xaxes(title_text="Response Time (ms)")
    return fig


# ---------------------------------------------------------------------------
# Request Waterfall / Swimlane
# ---------------------------------------------------------------------------

PHASE_LABELS = {
    "wait": "Wait (cap)",
    "cpu":  "CPU",
    "io":   "IO",
}

def create_request_waterfall(
    records: List[RequestRecord],
    max_requests: int = 40,
    time_window: Optional[Tuple[float, float]] = None,
) -> go.Figure:
    """
    Swimlane showing per-request phases from the phases list.
    Each row is one request.
    """
    if time_window:
        filtered = [r for r in records
                    if r.arrival_time >= time_window[0]
                    and r.arrival_time <= time_window[1]]
    else:
        filtered = list(records)
    filtered = filtered[:max_requests]

    if not filtered:
        fig = go.Figure()
        fig.add_annotation(text="No requests in this window", x=0.5, y=0.5,
                           xref="paper", yref="paper", showarrow=False)
        return fig

    fig = go.Figure()
    y_labels = []
    legend_shown = set()

    for i, rec in enumerate(reversed(filtered)):
        y_label = f"R{rec.request_id} [{rec.tier_name}] P{rec.pod_id}"
        y_labels.append(y_label)

        for phase_type, start, end in rec.phases:
            duration = end - start
            if duration < 0.01:
                continue
            color = PHASE_COLORS.get(phase_type, "#333")
            label = PHASE_LABELS.get(phase_type, phase_type)
            show = label not in legend_shown
            if show:
                legend_shown.add(label)
            fig.add_trace(go.Bar(
                x=[duration], y=[y_label], base=[start],
                orientation="h",
                marker=dict(color=color, opacity=0.85,
                            line=dict(color="white", width=0.5)),
                name=label, showlegend=show,
                legendgroup=label,
                hovertemplate=(
                    f"{label}: {duration:.1f}ms<br>"
                    f"Tier: {rec.tier_name}<br>"
                    f"Pod: {rec.pod_id}<extra></extra>"
                ),
            ))

    fig.update_layout(
        barmode="overlay",
        xaxis_title="Time (ms)",
        yaxis=dict(categoryorder="array", categoryarray=y_labels),
        height=max(350, len(filtered) * 22 + 120),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(l=150),
    )
    return fig


# ---------------------------------------------------------------------------
# Resource Utilization Timeline
# ---------------------------------------------------------------------------

def create_utilization_timeline(
    records: List[RequestRecord],
    config: SimConfig,
    time_resolution_ms: float = 20.0,
    max_pods: int = 6,
) -> go.Figure:
    """Worker slot occupancy over time per pod."""
    if not records:
        return go.Figure()

    t_min = min(r.arrival_time for r in records)
    t_max = max(r.end_time for r in records)
    time_pts = np.arange(t_min, t_max, time_resolution_ms)

    pods_shown = min(config.num_pods, max_pods)
    fig = make_subplots(rows=pods_shown, cols=1,
                        subplot_titles=[f"Pod {i}" for i in range(pods_shown)],
                        shared_xaxes=True, vertical_spacing=0.06)

    # Pre-group records by pod
    by_pod = {i: [] for i in range(pods_shown)}
    for r in records:
        if r.pod_id < pods_shown:
            by_pod[r.pod_id].append(r)

    for pod_id in range(pods_shown):
        pod_recs = by_pod[pod_id]
        cpu_active = np.zeros(len(time_pts))
        io_active = np.zeros(len(time_pts))
        waiting = np.zeros(len(time_pts))

        for r in pod_recs:
            for phase_type, start, end in r.phases:
                for ti, t in enumerate(time_pts):
                    if start <= t < end:
                        if phase_type == "cpu":
                            cpu_active[ti] += 1
                        elif phase_type == "io":
                            io_active[ti] += 1
                        elif phase_type == "wait":
                            waiting[ti] += 1

        row = pod_id + 1
        fig.add_trace(go.Scatter(
            x=time_pts, y=cpu_active, mode="lines", name="CPU active",
            fill="tozeroy", line=dict(color="#2980b9", width=1),
            fillcolor=hex_to_rgba("#2980b9", 0.4),
            showlegend=(pod_id == 0),
            hovertemplate="t=%{x:.0f}ms — CPU: %{y}<extra></extra>",
        ), row=row, col=1)

        fig.add_trace(go.Scatter(
            x=time_pts, y=(cpu_active + io_active), mode="lines", name="IO in-flight",
            fill="tonexty", line=dict(color="#95a5a6", width=1),
            fillcolor=hex_to_rgba("#95a5a6", 0.25),
            showlegend=(pod_id == 0),
            hovertemplate="t=%{x:.0f}ms — IO: %{y}<extra></extra>",
        ), row=row, col=1)

        fig.add_trace(go.Scatter(
            x=time_pts, y=(cpu_active + io_active + waiting), mode="lines",
            name="Waiting", fill="tonexty",
            line=dict(color="#e74c3c", width=1),
            fillcolor=hex_to_rgba("#e74c3c", 0.2),
            showlegend=(pod_id == 0),
            hovertemplate="t=%{x:.0f}ms — Waiting: %{y}<extra></extra>",
        ), row=row, col=1)

        # Capacity line
        fig.add_hline(y=config.effective_workers, line_dash="dash",
                      line_color="black", opacity=0.5,
                      annotation_text=f"workers={config.effective_workers}",
                      row=row, col=1)

    fig.update_layout(height=200 * pods_shown, hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02))
    fig.update_xaxes(title_text="Time (ms)", row=pods_shown, col=1)
    return fig


# ---------------------------------------------------------------------------
# Phase Gantt
# ---------------------------------------------------------------------------

def create_phase_gantt(
    records: List[RequestRecord],
    config: SimConfig,
    time_window: Optional[Tuple[float, float]] = None,
    max_pods: int = 4,
) -> go.Figure:
    """
    Gantt chart with CPU/IO/wait phase coloring per pod.
    Each request's phases are shown on its pod row.
    """
    pods_shown = min(config.num_pods, max_pods)

    if time_window:
        tw_start, tw_end = time_window
    else:
        times = [r.arrival_time for r in records if r.pod_id < pods_shown]
        if not times:
            return go.Figure()
        mid = np.median(times)
        tw_start, tw_end = mid - 500, mid + 1500

    filtered = [
        r for r in records
        if r.pod_id < pods_shown
        and r.end_time >= tw_start
        and r.arrival_time <= tw_end
    ]

    if not filtered:
        fig = go.Figure()
        fig.add_annotation(text="No requests in this window", x=0.5, y=0.5,
                           xref="paper", yref="paper", showarrow=False)
        return fig

    fig = go.Figure()
    y_labels = [f"Pod {p}" for p in range(pods_shown)]

    legend_shown = set()

    for rec in filtered:
        y_label = f"Pod {rec.pod_id}"

        for phase_type, start, end in rec.phases:
            duration = end - start
            if duration < 0.1:
                continue
            # Only show CPU and wait on gantt (IO = worker free, shown as gap)
            if phase_type == "io":
                continue

            color = PHASE_COLORS.get(phase_type, "#333")
            label = PHASE_LABELS.get(phase_type, phase_type)
            opacity = 0.9 if phase_type == "cpu" else 0.5
            show = label not in legend_shown
            if show:
                legend_shown.add(label)
            fig.add_trace(go.Bar(
                x=[duration], y=[y_label],
                base=[max(start, tw_start)],
                orientation="h",
                marker=dict(color=color, opacity=opacity,
                            line=dict(color="white", width=0.3)),
                name=label, showlegend=show, legendgroup=label,
                hovertemplate=(
                    f"Tier: {rec.tier_name}<br>"
                    f"{label}: {duration:.1f}ms<extra></extra>"
                ),
            ))

    fig.update_layout(
        barmode="overlay",
        xaxis_title="Time (ms)", xaxis_range=[tw_start, tw_end],
        yaxis=dict(categoryorder="array", categoryarray=y_labels[::-1]),
        height=max(250, pods_shown * 60 + 100),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


# ---------------------------------------------------------------------------
# Comparison Chart
# ---------------------------------------------------------------------------

def create_comparison_chart(
    dimension_name: str,
    dimension_values: list,
    metrics_by_value: Dict,
    highlight_metrics: Optional[List[str]] = None,
) -> go.Figure:
    """Line chart showing latency percentiles as one dimension varies."""
    if highlight_metrics is None:
        highlight_metrics = ["p50", "p90", "p99", "p999"]

    metric_colors = {
        "p50": "#27ae60", "p90": "#f39c12",
        "p95": "#e67e22", "p99": "#e74c3c",
        "p999": "#8e44ad", "mean": "#2980b9",
        "mean_wait": "#95a5a6",
    }
    metric_labels = {
        "p50": "P50", "p90": "P90", "p95": "P95",
        "p99": "P99", "p999": "P99.9", "mean": "Mean",
        "mean_wait": "Mean Wait",
    }

    fig = go.Figure()
    x_vals = [str(v) for v in dimension_values]

    for metric in highlight_metrics:
        y_vals = [metrics_by_value[v].get(metric, 0) for v in dimension_values]
        fig.add_trace(go.Scatter(
            x=x_vals, y=y_vals, mode="lines+markers",
            name=metric_labels.get(metric, metric),
            line=dict(color=metric_colors.get(metric, "#333"), width=2.5),
            marker=dict(size=8),
            hovertemplate=f"{metric_labels.get(metric, metric)}: " + "%{y:.1f}ms<extra></extra>",
        ))

    dim_labels = {
        "haskell_n": "Haskell -N (capabilities)",
        "num_pods": "Number of Pods",
        "pod_cpu_cores": "Pod CPU Cores",
        "io_fraction": "IO Fraction",
        "io_interleaves": "IO Interleaves",
        "num_producers": "Number of Producers",
        "lb_strategy": "LB Strategy",
    }

    fig.update_layout(
        xaxis_title=dim_labels.get(dimension_name, dimension_name),
        yaxis_title="Response Time (ms)",
        height=450,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig
