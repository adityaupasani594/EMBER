"""Generate publication-quality summary figures from the real-LLM Ollama pilot."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROUTER_LABELS = {
    "fixed_threshold": "Fixed Threshold",
    "learned_router": "Learned Router",
    "eaar": "EAAR (Ours)",
    "always_largest": "Always Largest (7B)",
    "cascade": "Sequential Cascade",
}

ROUTER_COLORS = {
    "fixed_threshold": "#2a9d8f",
    "learned_router": "#457b9d",
    "eaar": "#e76f51",
    "always_largest": "#264653",
    "cascade": "#b56576",
}

STAGE_ORDER = ["REFLEX", "KNOWLEDGE", "REASONING"]
STAGE_LABELS = {
    "REFLEX": "Stage 0: Qwen2.5-0.5B",
    "KNOWLEDGE": "Stage 1: Qwen2.5-3B",
    "REASONING": "Stage 2: Qwen2.5-7B",
}
STAGE_COLORS = {
    "REFLEX": "#8ecae6",
    "KNOWLEDGE": "#219ebc",
    "REASONING": "#023047",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 200,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def _pareto_frontier(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return non-dominated (min x, max y) points sorted by ascending x."""
    sorted_pts = sorted(points, key=lambda p: (p[0], -p[1]))
    frontier: list[tuple[float, float]] = []
    best_y = -1.0
    for x, y in sorted_pts:
        if y > best_y:
            frontier.append((x, y))
            best_y = y
    return frontier


def plot_pareto_energy(summary: dict, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    pts: list[tuple[float, float]] = []

    for key, stats in summary.items():
        x = float(stats["mean_energy_joules"])
        y = float(stats["accuracy"]) * 100.0
        pts.append((x, y))
        marker = "*" if key == "eaar" else ("X" if key == "cascade" else "o")
        size = 210 if key == "eaar" else 110
        ax.scatter(
            x,
            y,
            s=size,
            color=ROUTER_COLORS.get(key, "#333333"),
            marker=marker,
            zorder=4,
            edgecolors="white",
            linewidths=0.9,
            label=ROUTER_LABELS.get(key, key),
        )
        offset = (-6, 8) if key != "always_largest" else (-55, -22)
        if key == "eaar":
            offset = (-40, 10)
        elif key == "cascade":
            offset = (-55, 10)
        ax.annotate(
            f"{ROUTER_LABELS.get(key, key)}\n({x:.1f}J, {y:.1f}%)",
            xy=(x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.5,
            color="#222222",
        )

    frontier = _pareto_frontier(pts)
    if len(frontier) >= 2:
        fx, fy = zip(*frontier)
        ax.plot(fx, fy, linestyle="--", color="#264653", alpha=0.65, linewidth=1.6, zorder=2, label="Pareto Frontier")

    ax.set_title("Accuracy vs. Measured Hardware Energy (GSM8K + MMLU, n=160)")
    ax.set_xlabel("Mean Energy per Query (Joules, Apple Silicon powermetrics)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(48, 78)
    ax.set_xlim(5, 48)
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)
    fig.tight_layout()
    out_path = out_dir / "pareto_energy_accuracy.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_pareto_latency(summary: dict, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    pts: list[tuple[float, float]] = []

    for key, stats in summary.items():
        x = float(stats["mean_latency_ms"]) / 1000.0
        y = float(stats["accuracy"]) * 100.0
        pts.append((x, y))
        marker = "*" if key == "eaar" else ("X" if key == "cascade" else "o")
        size = 210 if key == "eaar" else 110
        ax.scatter(
            x,
            y,
            s=size,
            color=ROUTER_COLORS.get(key, "#333333"),
            marker=marker,
            zorder=4,
            edgecolors="white",
            linewidths=0.9,
            label=ROUTER_LABELS.get(key, key),
        )
        offset = (6, 6)
        if key == "eaar":
            offset = (8, -6)
        elif key == "always_largest":
            offset = (-65, 8)
        elif key == "cascade":
            offset = (-55, 8)
        ax.annotate(
            f"{ROUTER_LABELS.get(key, key)}\n({x:.2f}s, {y:.1f}%)",
            xy=(x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.5,
            color="#222222",
        )

    frontier = _pareto_frontier(pts)
    if len(frontier) >= 2:
        fx, fy = zip(*frontier)
        ax.plot(fx, fy, linestyle="--", color="#264653", alpha=0.65, linewidth=1.6, zorder=2, label="Pareto Frontier")

    ax.set_title("Accuracy vs. Mean Latency (GSM8K + MMLU, n=160)")
    ax.set_xlabel("Mean Latency per Query (seconds)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(48, 78)
    ax.set_xlim(2.0, 9.0)
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)
    fig.tight_layout()
    out_path = out_dir / "pareto_latency_accuracy.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_stage_and_benchmark_breakdown(summary: dict, records_path: Path, out_dir: Path) -> Path:
    routers = list(summary.keys())
    labels = [ROUTER_LABELS.get(r, r) for r in routers]

    # Compute per-benchmark accuracy from records.csv
    bench_acc: dict[str, dict[str, float]] = defaultdict(dict)
    if records_path.exists():
        grouped: dict[tuple[str, str], list[bool]] = defaultdict(list)
        with records_path.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                grouped[(row["router"], row["benchmark"])].append(row["correct"] == "True")
        for (r, b), vals in grouped.items():
            bench_acc[r][b] = (sum(vals) / len(vals)) * 100.0 if vals else 0.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))

    # Left: Stage allocation stacked bar chart
    x = np.arange(len(routers))
    bottom = np.zeros(len(routers))
    for stage in STAGE_ORDER:
        counts = np.array([summary[r].get("stage_counts", {}).get(stage, 0) for r in routers], dtype=float)
        ax1.bar(
            x,
            counts,
            bottom=bottom,
            label=STAGE_LABELS[stage],
            color=STAGE_COLORS[stage],
            width=0.58,
        )
        bottom += counts

    ax1.set_title("Model Stage Selection per Router (n=160)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=18, ha="right", fontsize=9)
    ax1.set_ylabel("Queries Routed")
    ax1.set_ylim(0, 205)
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Right: Per-benchmark accuracy grouped bar chart
    width = 0.35
    gsm8k_vals = [bench_acc[r].get("gsm8k", 0.0) for r in routers]
    mmlu_vals = [bench_acc[r].get("mmlu", 0.0) for r in routers]

    b1 = ax2.bar(x - width / 2, gsm8k_vals, width, label="GSM8K (Math)", color="#2a9d8f")
    b2 = ax2.bar(x + width / 2, mmlu_vals, width, label="MMLU (Knowledge)", color="#e9c46a")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(
                f"{h:.0f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax2.set_title("Per-Benchmark Accuracy Breakdown")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=18, ha="right", fontsize=9)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(0, 118)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.tight_layout()
    out_path = out_dir / "stage_and_benchmark_breakdown.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate summary figures for the real-LLM pilot.")
    parser.add_argument("--summary", default="results/real_pilot/summary.json")
    parser.add_argument("--records", default="results/real_pilot/records.csv")
    parser.add_argument("--output-dir", default="results/figures/real_pilot")
    args = parser.parse_args()

    _configure_style()
    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs = [
        plot_pareto_energy(summary, out_dir),
        plot_pareto_latency(summary, out_dir),
        plot_stage_and_benchmark_breakdown(summary, Path(args.records), out_dir),
    ]
    for path in outputs:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
