"""Plotting helpers for evaluation outputs."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.eval.runner import AggregateMetrics, EvaluationRun


def _ensure_parent(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_pareto_curves(run: EvaluationRun, output_dir: str | Path) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    energy_path = _ensure_parent(output_dir / "pareto_accuracy_energy.png")
    latency_path = _ensure_parent(output_dir / "pareto_accuracy_latency.png")
    stage_path = _ensure_parent(output_dir / "stage_breakdown.png")

    plt.figure(figsize=(7, 5))
    for point in run.pareto_energy:
        plt.scatter(point["energy_joules"], point["accuracy"], s=60)
        plt.text(point["energy_joules"], point["accuracy"], f" {point['router_name']}:{int(point['seed'])}", fontsize=8)
    plt.xlabel("Mean energy (J)")
    plt.ylabel("Accuracy")
    plt.title("Pareto Frontier: Accuracy vs Energy")
    plt.tight_layout()
    plt.savefig(energy_path, dpi=160)
    plt.close()

    plt.figure(figsize=(7, 5))
    for point in run.pareto_latency:
        plt.scatter(point["latency_ms"], point["accuracy"], s=60)
        plt.text(point["latency_ms"], point["accuracy"], f" {point['router_name']}:{int(point['seed'])}", fontsize=8)
    plt.xlabel("Mean latency (ms)")
    plt.ylabel("Accuracy")
    plt.title("Pareto Frontier: Accuracy vs Latency")
    plt.tight_layout()
    plt.savefig(latency_path, dpi=160)
    plt.close()

    grouped: dict[str, list[AggregateMetrics]] = defaultdict(list)
    for aggregate in run.aggregates:
        grouped[aggregate.router_name].append(aggregate)

    router_names = sorted(grouped)
    mean_energy = [sum(a.mean_energy_joules for a in grouped[name]) / len(grouped[name]) for name in router_names]
    mean_latency = [sum(a.mean_latency_ms for a in grouped[name]) / len(grouped[name]) for name in router_names]

    x = range(len(router_names))
    plt.figure(figsize=(9, 5))
    plt.bar([idx - 0.2 for idx in x], mean_energy, width=0.4, label="Mean energy")
    plt.bar([idx + 0.2 for idx in x], mean_latency, width=0.4, label="Mean latency")
    plt.xticks(list(x), router_names, rotation=20)
    plt.title("Per-router Resource Breakdown")
    plt.legend()
    plt.tight_layout()
    plt.savefig(stage_path, dpi=160)
    plt.close()

    return [energy_path, latency_path, stage_path]
