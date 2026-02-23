#!/usr/bin/env python3
"""
Batch-mode Haskell/K8s Request Flow Simulator
==============================================

Runs the full simulation and generates static PNG charts.

Models the request path:
  Load Generator -> Istio LB -> Pod (CFS) -> Haskell RTS (N caps) -> CPU/IO

Usage:
    pip install -r requirements.txt
    python simulator.py
"""

import os
import time
from collections import OrderedDict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from sim_config import SimConfig, RequestTier
from sim_engine import run_simulation, compute_metrics, RequestRecord

# =============================================================================
# Configuration — edit these to match your workload
# =============================================================================

BASE_CONFIG = SimConfig(
    tiers=(
        RequestTier("light", 0.95, 20.0),
        RequestTier("heavy", 0.05, 500.0),
    ),
    io_fraction=0.0,
    num_hosts=10,
    cores_per_host=4,
    pod_cpu_cores=4.0,
    haskell_n=1,
    num_pods=6,
    num_producers=5,
    requests_per_producer=200,
)

# Scenarios: sweep Haskell -N while keeping everything else fixed
SCENARIOS = OrderedDict([
    ("N=1 (baseline)", {"haskell_n": 1, "color": "#e74c3c", "marker": "o"}),
    ("N=2",            {"haskell_n": 2, "color": "#f39c12", "marker": "s"}),
    ("N=4",            {"haskell_n": 4, "color": "#27ae60", "marker": "D"}),
    ("N=8",            {"haskell_n": 8, "color": "#2980b9", "marker": "^"}),
])

OUTPUT_DIR = "output"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
})


# =============================================================================
# Simulation Runner
# =============================================================================

def run_all_scenarios():
    results = OrderedDict()

    for name, scenario in SCENARIOS.items():
        import dataclasses
        config = dataclasses.replace(BASE_CONFIG, haskell_n=scenario["haskell_n"])

        print(f"\n{'=' * 60}")
        print(f"  Scenario: {name}")
        print(f"  {config.num_pods} pods, {config.pod_cpu_cores} CPU/pod, "
              f"N={config.haskell_n}, IO={config.io_fraction:.0%}")
        print(f"  Effective workers/pod: {config.effective_workers}")
        print(f"  Overcommit: {config.max_overcommit:.2f}x")
        print(f"{'=' * 60}")

        t0 = time.time()
        records = run_simulation(config)
        elapsed = time.time() - t0
        metrics = compute_metrics(records)

        results[name] = {
            "records": records,
            "metrics": metrics,
            "config": config,
            "color": scenario["color"],
            "marker": scenario["marker"],
        }

        print(f"  Completed in {elapsed:.1f}s | {metrics['count']:,} requests")
        print(f"  Mean: {metrics['mean']:.1f}ms | P50: {metrics['p50']:.1f}ms")
        print(f"  P90: {metrics['p90']:.1f}ms | P99: {metrics['p99']:.1f}ms")
        print(f"  P99.9: {metrics['p999']:.1f}ms | Max: {metrics['max']:.1f}ms")
        print(f"  Mean Wait: {metrics['mean_wait']:.1f}ms | Mean CPU: {metrics['mean_cpu']:.1f}ms")

    return results


# =============================================================================
# Visualizations
# =============================================================================

def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def plot_cdf_comparison(results):
    """CDF of response times across all scenarios."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

    for name, data in results.items():
        times = np.sort([r.total_time for r in data["records"]])
        cdf = np.arange(1, len(times) + 1) / len(times)

        ax1.plot(times, cdf, label=name, color=data["color"], linewidth=2.5)

        mask = cdf >= 0.90
        ax2.plot(times[mask], cdf[mask], label=name,
                 color=data["color"], linewidth=2.5)

    for ax in [ax1, ax2]:
        for p, label in [(0.50, "P50"), (0.90, "P90"), (0.99, "P99"), (0.999, "P99.9")]:
            ax.axhline(y=p, color="gray", linestyle="--", alpha=0.4, linewidth=0.8)
        ax.set_xlabel("Response Time (ms)")
        ax.set_ylabel("Cumulative Probability")
        ax.legend(fontsize=10)

    ax1.set_title("Full CDF of Response Times")
    ax1.set_xlim(left=0)
    ax2.set_title("Tail Latency CDF (P90+)")
    ax2.set_ylim(0.90, 1.001)

    fig.suptitle(
        f"Response Time CDF — Haskell -N Comparison\n"
        f"({BASE_CONFIG.num_pods} pods, {BASE_CONFIG.pod_cpu_cores} CPU/pod, "
        f"IO={BASE_CONFIG.io_fraction:.0%})",
        fontsize=14, fontweight="bold", y=1.02
    )

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "cdf_comparison.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {path}")
    plt.close(fig)


def plot_percentile_bars(results):
    """Grouped bar chart of latency percentiles."""
    percentiles = ["p90", "p95", "p99", "p999"]
    labels = ["P90", "P95", "P99", "P99.9"]

    x = np.arange(len(percentiles))
    n = len(results)
    width = 0.8 / n

    fig, ax = plt.subplots(figsize=(14, 8))

    for i, (name, data) in enumerate(results.items()):
        values = [data["metrics"][p] for p in percentiles]
        offset = (i - n / 2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=name,
                      color=data["color"], alpha=0.85,
                      edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 8, f"{val:.0f}",
                    ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_xlabel("Latency Percentile")
    ax.set_ylabel("Response Time (ms)")
    ax.set_title("Tail Latency: Haskell -N Comparison\n(Lower is better)",
                 fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.legend(fontsize=10, loc="upper left")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "percentile_comparison.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {path}")
    plt.close(fig)


def plot_response_time_histogram(results):
    """Side-by-side histograms of response time distributions."""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 6), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, (name, data) in zip(axes, results.items()):
        times = np.array([r.total_time for r in data["records"]])
        clip_val = np.percentile(times, 99.5)
        clipped = times[times <= clip_val]

        ax.hist(clipped, bins=80, color=data["color"], alpha=0.75,
                edgecolor="white", linewidth=0.3)

        p99 = data["metrics"]["p99"]
        mean = data["metrics"]["mean"]
        ax.axvline(p99, color="black", linestyle="--", linewidth=1.5,
                   label=f"P99 = {p99:.0f}ms")
        ax.axvline(mean, color="navy", linestyle="-", linewidth=1.5,
                   label=f"Mean = {mean:.0f}ms")
        ax.set_xlabel("Response Time (ms)")
        ax.set_title(name, fontweight="bold")
        ax.legend(fontsize=9)

    axes[0].set_ylabel("Request Count")
    fig.suptitle("Response Time Distribution by -N Configuration",
                 fontsize=14, fontweight="bold", y=1.02)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "histogram_comparison.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {path}")
    plt.close(fig)


def plot_waterfall(results):
    """Request waterfall showing phases for the baseline scenario."""
    # Use the first (baseline) scenario
    name = list(results.keys())[0]
    records = results[name]["records"]

    # Pick 30 requests from the middle of the simulation
    mid = len(records) // 2
    subset = records[mid:mid + 30]

    if not subset:
        return

    fig, ax = plt.subplots(figsize=(16, 10))

    phase_colors = {
        "wait":     "#f39c12",
        "cfs_wait": "#e74c3c",
        "cpu":      "#2980b9",
        "io":       "#95a5a6",
    }

    y_labels = []
    for i, rec in enumerate(reversed(subset)):
        y = i
        y_labels.append(f"R{rec.request_id} [{rec.tier_name}]")

        for phase_type, start, end in rec.phases:
            duration = end - start
            if duration > 0.1:
                color = phase_colors.get(phase_type, "#333")
                ax.barh(y, duration, left=start, height=0.7,
                        color=color, alpha=0.85, edgecolor="white", linewidth=0.3)

    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels(y_labels, fontsize=8, fontfamily="monospace")
    ax.set_xlabel("Time (ms)")
    ax.set_title(f"Request Waterfall — {name}\n"
                 "(Orange=Wait, Blue=CPU, Gray=IO)",
                 fontweight="bold")

    # Legend
    patches = [
        mpatches.Patch(color="#f39c12", label="Wait (cap)"),
        mpatches.Patch(color="#e74c3c", label="Wait (CFS)"),
        mpatches.Patch(color="#2980b9", label="CPU"),
        mpatches.Patch(color="#95a5a6", label="IO"),
    ]
    ax.legend(handles=patches, loc="upper right", fontsize=9)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "request_waterfall.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {path}")
    plt.close(fig)


def plot_improvement_summary(results):
    """Bar chart showing P99/P99.9 improvement vs baseline."""
    baseline_name = list(results.keys())[0]
    baseline = results[baseline_name]["metrics"]

    if baseline["p99"] == 0:
        return

    names = []
    p99_imps = []
    p999_imps = []
    colors = []

    for name, data in results.items():
        names.append(name)
        p99_imps.append((1 - data["metrics"]["p99"] / baseline["p99"]) * 100)
        p999_imps.append((1 - data["metrics"]["p999"] / baseline["p999"]) * 100)
        colors.append(data["color"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    bars1 = ax1.barh(names, p99_imps, color=colors, alpha=0.85, height=0.6)
    for bar, val in zip(bars1, p99_imps):
        ax1.text(max(val + 1, 5), bar.get_y() + bar.get_height() / 2,
                 f"{val:.1f}%", va="center", fontweight="bold")
    ax1.set_xlabel("P99 Latency Reduction (%)")
    ax1.set_title("P99 Improvement vs Baseline", fontweight="bold")

    bars2 = ax2.barh(names, p999_imps, color=colors, alpha=0.85, height=0.6)
    for bar, val in zip(bars2, p999_imps):
        ax2.text(max(val + 1, 5), bar.get_y() + bar.get_height() / 2,
                 f"{val:.1f}%", va="center", fontweight="bold")
    ax2.set_xlabel("P99.9 Latency Reduction (%)")
    ax2.set_title("P99.9 Improvement vs Baseline", fontweight="bold")

    fig.suptitle("Tail Latency Improvement from Increasing Haskell -N",
                 fontsize=15, fontweight="bold", y=1.02)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "improvement_summary.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {path}")
    plt.close(fig)


# =============================================================================
# Summary Table
# =============================================================================

def print_summary_table(results):
    print("\n" + "=" * 90)
    print("  SIMULATION RESULTS")
    print("=" * 90)
    print(f"\n  Base Configuration:")
    print(f"    Pods:                    {BASE_CONFIG.num_pods}")
    print(f"    Pod CPU cores:           {BASE_CONFIG.pod_cpu_cores}")
    print(f"    Physical hosts:          {BASE_CONFIG.num_hosts} x {BASE_CONFIG.cores_per_host} cores = {BASE_CONFIG.total_physical_cores} total")
    print(f"    IO fraction:             {BASE_CONFIG.io_fraction:.0%}")
    print(f"    Max overcommit:          {BASE_CONFIG.max_overcommit:.2f}x")
    print(f"    Tiers:                   {', '.join(f'{t.name}({t.percentage:.0%}@{t.service_time_ms:.0f}ms)' for t in BASE_CONFIG.tiers)}")
    print(f"    Avg service time:        {BASE_CONFIG.avg_service_time_ms:.1f}ms")
    print(f"    Producers:               {BASE_CONFIG.num_producers} x {BASE_CONFIG.requests_per_producer} req (closed-loop)")

    col_width = 18
    header = f"\n  {'Metric':<25}"
    for name in results:
        header += f"{name:>{col_width}}"
    print(header)
    print("  " + "-" * (25 + col_width * len(results)))

    metrics_list = [
        ("Haskell -N",         lambda d: f"{d['config'].haskell_n}"),
        ("Eff. Workers/Pod",   lambda d: f"{d['config'].effective_workers}"),
        ("Requests",           lambda d: f"{d['metrics']['count']:,}"),
        ("",                   None),
        ("Mean (ms)",          lambda d: f"{d['metrics']['mean']:.1f}"),
        ("P50 (ms)",           lambda d: f"{d['metrics']['p50']:.1f}"),
        ("P90 (ms)",           lambda d: f"{d['metrics']['p90']:.1f}"),
        ("P95 (ms)",           lambda d: f"{d['metrics']['p95']:.1f}"),
        ("P99 (ms)",           lambda d: f"{d['metrics']['p99']:.1f}"),
        ("P99.9 (ms)",         lambda d: f"{d['metrics']['p999']:.1f}"),
        ("Max (ms)",           lambda d: f"{d['metrics']['max']:.1f}"),
        ("",                   None),
        ("Mean Wait (ms)",     lambda d: f"{d['metrics']['mean_wait']:.1f}"),
        ("Mean CFS Wait (ms)", lambda d: f"{d['metrics'].get('mean_cfs_wait', 0):.1f}"),
        ("Mean CPU (ms)",      lambda d: f"{d['metrics']['mean_cpu']:.1f}"),
        ("Mean IO (ms)",       lambda d: f"{d['metrics']['mean_io']:.1f}"),
    ]

    for metric_name, fn in metrics_list:
        if fn is None:
            print()
            continue
        row = f"  {metric_name:<25}"
        for name, data in results.items():
            row += f"{fn(data):>{col_width}}"
        print(row)

    # Improvement vs baseline
    baseline_name = list(results.keys())[0]
    baseline = results[baseline_name]["metrics"]
    if baseline["p99"] > 0:
        print()
        for pct, label in [("p99", "P99 Improvement"), ("p999", "P99.9 Improvement")]:
            row = f"  {label:<25}"
            for name, data in results.items():
                imp = (1 - data["metrics"][pct] / baseline[pct]) * 100
                row += f"{imp:>{col_width - 1}.1f}%"
            print(row)

    print("\n" + "=" * 90)


# =============================================================================
# Main
# =============================================================================

def main():
    print()
    print("=" * 60)
    print("  Haskell/K8s Request Flow Simulator — Batch Mode")
    print("  SimPy Discrete Event Simulation")
    print("=" * 60)

    ensure_output_dir()

    print("\nRunning scenarios...")
    results = run_all_scenarios()

    print_summary_table(results)

    print("\nGenerating visualizations...")
    plot_cdf_comparison(results)
    plot_percentile_bars(results)
    plot_response_time_histogram(results)
    plot_waterfall(results)
    plot_improvement_summary(results)

    print("\n" + "=" * 60)
    print("  Done! Output saved to ./output/")
    print("=" * 60)


if __name__ == "__main__":
    main()
