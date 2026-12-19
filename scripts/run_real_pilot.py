"""Run a real-LLM pilot evaluation using local Ollama models on GSM8K + MMLU."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median
from typing import Callable

import yaml
from tqdm import tqdm

from src.baselines.routers import AlwaysLargestModelRouter, FixedThresholdRouter
from src.budget import BudgetTracker
from src.eval.real_benchmarks import (
    RealBenchmarkExample,
    grade_example,
    load_benchmark_suite,
)
from src.measurement.energy_meter import EnergyMeter
from src.router.base import RoutingPolicy
from src.router.cascade import CascadeRouter, extract_query_features
from src.router.eaar import (
    EAARCalibration,
    EnergyAwareAdaptiveRouter,
    StageUtilityProfile,
    _balanced_threshold,
)
from src.stages.ollama_stage import OllamaStage
from src.types import Answer, Query, StageID
from src.verifier.gate import ThresholdGate
from src.verifier.learned import LearnedVerifier
from src.verifier.rule_based import RuleBasedVerifier


def _build_ollama_stages(cfg: dict) -> list[OllamaStage]:
    ollama_cfg = cfg.get("ollama", {})
    meas_cfg = cfg.get("measurement", {})
    meter = EnergyMeter(
        default_power_watts=float(meas_cfg.get("default_power_watts", 15.0)),
        use_powermetrics=bool(meas_cfg.get("use_powermetrics", True)),
        sample_interval_ms=int(meas_cfg.get("sample_interval_ms", 100)),
    )
    models = ollama_cfg.get("models", {})
    stage_order = [
        ("REFLEX", StageID.REFLEX),
        ("KNOWLEDGE", StageID.KNOWLEDGE),
        ("REASONING", StageID.REASONING),
        ("DEEP_REASON", StageID.DEEP_REASON),
        ("EXPERT_SELECT", StageID.EXPERT_SELECT),
    ]
    stages: list[OllamaStage] = []
    for name, stage_id in stage_order:
        if name in models and models[name]:
            stages.append(
                OllamaStage(
                    stage_id=stage_id,
                    model=str(models[name]),
                    base_url=str(ollama_cfg.get("base_url", "http://127.0.0.1:11434")),
                    temperature=float(ollama_cfg.get("temperature", 0.0)),
                    max_tokens=int(ollama_cfg.get("max_tokens", 512)),
                    timeout_seconds=float(ollama_cfg.get("timeout_seconds", 120.0)),
                    energy_meter=meter,
                )
            )
    if not stages:
        raise ValueError("No Ollama models configured under ollama.models.")
    return stages


def _query_for_example(ex: RealBenchmarkExample) -> Query:
    max_tokens = 32 if ex.benchmark == "mmlu" else 512
    return Query(
        text=ex.prompt,
        query_id=ex.query_id,
        metadata={
            "max_tokens": max_tokens,
        },
    )


class LearnedQueryRouter(RoutingPolicy):
    """RouteLLM-style learned binary/multi-stage query router trained on validation."""

    def __init__(self, stages: list[OllamaStage], val_examples: list[RealBenchmarkExample]) -> None:
        from sklearn.linear_model import LogisticRegression

        self._stages = stages
        # Train a classifier predicting whether the cheapest stage suffices (0)
        # or the largest stage is needed (len(stages) - 1), using validation labels.
        X: list[list[float]] = []
        y: list[int] = []
        cheapest = stages[0]
        largest_idx = len(stages) - 1
        for ex in val_examples:
            q = _query_for_example(ex)
            ans = cheapest.generate(q)
            cheapest_ok = grade_example(ex, ans.text)
            X.append(extract_query_features(q))
            y.append(0 if cheapest_ok else largest_idx)

        self._fallback_idx = largest_idx
        self._clf = None
        if len(set(y)) >= 2:
            clf = LogisticRegression(max_iter=500)
            clf.fit(X, y)
            self._clf = clf
        elif y:
            self._fallback_idx = y[0]

    def route(self, query: Query) -> Answer:
        if self._clf is not None:
            idx = int(self._clf.predict([extract_query_features(query)])[0])
        else:
            idx = self._fallback_idx
        idx = max(0, min(idx, len(self._stages) - 1))
        answer = self._stages[idx].generate(query)
        answer.confidence = 1.0
        return answer


def _calibrate_eaar_real(
    stages: list[OllamaStage],
    val_examples: list[RealBenchmarkExample],
    verifier: LearnedVerifier,
    *,
    target_precision: float,
    lambda_energy: float,
    lambda_latency: float,
) -> EAARCalibration:
    """Calibrate EAAR with per-query accuracy, energy, and latency predictors."""
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X_val = [extract_query_features(_query_for_example(ex)) for ex in val_examples]
    stage_profiles: dict[StageID, StageUtilityProfile] = {}

    for stage in stages:
        scores: list[float] = []
        labels: list[bool] = []
        energies: list[float] = []
        latencies: list[float] = []

        pbar = tqdm(val_examples, desc=f"eaar_cal[{stage.stage_id.name}]", unit="q")
        for ex in pbar:
            query = _query_for_example(ex)
            answer = stage.generate(query)
            confidence = verifier.score(query, answer)
            correct = grade_example(ex, answer.text)
            scores.append(confidence)
            labels.append(correct)
            energies.append(answer.energy_joules)
            latencies.append(answer.latency_ms)

        global_acc = sum(labels) / max(1, len(labels))
        threshold = _balanced_threshold(scores, labels, target_precision)

        acc_model = None
        if len(set(labels)) >= 2:
            acc_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
            acc_model.fit(X_val, [1 if ok else 0 for ok in labels])

        energy_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        energy_model.fit(X_val, energies)

        latency_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        latency_model.fit(X_val, latencies)

        stage_profiles[stage.stage_id] = StageUtilityProfile(
            stage_id=stage.stage_id,
            predicted_accuracy=global_acc,
            predicted_energy_joules=mean(energies) if energies else 0.0,
            predicted_latency_ms=mean(latencies) if latencies else 0.0,
            threshold=threshold,
            accuracy_model=acc_model,
            energy_model=energy_model,
            latency_model=latency_model,
        )

    return EAARCalibration(
        stage_profiles=stage_profiles,
        target_precision=target_precision,
        validation_size=len(val_examples),
        lambda_energy=lambda_energy,
        lambda_latency=lambda_latency,
    )


def _split_val_eval(
    examples: list[RealBenchmarkExample],
    val_fraction: float,
) -> tuple[list[RealBenchmarkExample], list[RealBenchmarkExample]]:
    """Split each benchmark into validation and evaluation slices."""
    by_bench: dict[str, list[RealBenchmarkExample]] = {}
    for ex in examples:
        by_bench.setdefault(ex.benchmark, []).append(ex)
    val_examples: list[RealBenchmarkExample] = []
    eval_examples: list[RealBenchmarkExample] = []
    for bench_rows in by_bench.values():
        n_val = max(1, int(len(bench_rows) * val_fraction)) if len(bench_rows) > 1 else 0
        val_examples.extend(bench_rows[:n_val])
        eval_examples.extend(bench_rows[n_val:])
    return val_examples, eval_examples


def _build_routers(
    cfg: dict,
    *,
    val_examples: list[RealBenchmarkExample] | None = None,
) -> dict[str, Callable[[], RoutingPolicy]]:
    stages = _build_ollama_stages(cfg)
    verifier = LearnedVerifier.from_teacher(RuleBasedVerifier())
    thresholds = dict(cfg.get("thresholds", {}))
    budgets = cfg.get("budgets", {})
    lambdas = cfg.get("lambdas", {})
    eaar_cfg = cfg.get("eaar", {})
    energy_budget = float(budgets.get("energy_joules", 500.0))
    latency_budget = float(budgets.get("latency_ms", 60000.0))
    lambda_energy = float(lambdas.get("energy", 0.005))
    lambda_latency = float(lambdas.get("latency", 0.00002))
    lambda_regret = float(lambdas.get("regret", 0.20))

    def _budget() -> BudgetTracker:
        return BudgetTracker(
            energy_budget_joules=energy_budget,
            latency_budget_ms=latency_budget,
        )

    def _gate() -> ThresholdGate:
        return ThresholdGate(verifier=verifier, thresholds=thresholds)

    def _cascade_predictor(query: Query) -> int:
        # Purely query-text-based initial stage selection (no benchmark labels).
        return 0 if len(query.text.split()) < 45 else min(1, len(stages) - 1)

    routers: dict[str, Callable[[], RoutingPolicy]] = {
        "always_largest": lambda: AlwaysLargestModelRouter(stages=stages),
        "fixed_threshold": lambda: FixedThresholdRouter(
            stages=stages,
            default_threshold=float(thresholds.get("fixed_default", 0.45)),
        ),
        "cascade": lambda: CascadeRouter(
            stages=stages,
            gate=_gate(),
            budget=_budget(),
            lambda_regret=lambda_regret,
            predictor=_cascade_predictor,
            raise_on_budget=False,
        ),
    }

    if val_examples:
        routers["learned_router"] = lambda: LearnedQueryRouter(stages=stages, val_examples=val_examples)
        calibration = _calibrate_eaar_real(
            stages,
            val_examples,
            verifier,
            target_precision=float(eaar_cfg.get("target_precision", 0.70)),
            lambda_energy=lambda_energy,
            lambda_latency=lambda_latency,
        )
        routers["eaar"] = lambda: EnergyAwareAdaptiveRouter(
            stages=stages,
            calibration=calibration,
            verifier=verifier,
            lambda_energy=lambda_energy,
            lambda_latency=lambda_latency,
            feature_extractor=extract_query_features,
        )

    return routers


def run_pilot(
    *,
    config_path: str | Path = "configs/ollama_pilot.yaml",
    benchmarks: tuple[str, ...] = ("gsm8k", "mmlu"),
    limit_per_benchmark: int = 100,
    output_dir: str | Path = "results/real_pilot",
) -> dict:
    with Path(config_path).open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    examples: list[RealBenchmarkExample] = load_benchmark_suite(
        benchmarks,
        limit_per_benchmark=limit_per_benchmark,
    )
    val_fraction = float(cfg.get("eaar", {}).get("val_fraction", 0.20))
    val_examples, eval_examples = _split_val_eval(examples, val_fraction)
    routers = _build_routers(cfg, val_examples=val_examples)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    csv_path = out_path / "records.csv"
    summary_path = out_path / "summary.json"
    fieldnames = [
        "router",
        "query_id",
        "benchmark",
        "subject",
        "gold_answer",
        "stage_used",
        "confidence",
        "energy_joules",
        "latency_ms",
        "escalations",
        "correct",
    ]
    summary: dict[str, dict] = {}

    with csv_path.open("w", newline="", encoding="utf-8") as csv_fh:
        writer = csv.DictWriter(csv_fh, fieldnames=fieldnames)
        writer.writeheader()

        for router_name, factory in routers.items():
            router = factory()
            correct_flags: list[bool] = []
            energies: list[float] = []
            latencies: list[float] = []
            escalations: list[int] = []
            stage_counts: dict[str, int] = {}

            pbar = tqdm(eval_examples, desc=router_name, unit="q")
            for ex in pbar:
                query = _query_for_example(ex)
                answer = router.route(query)
                is_correct = grade_example(ex, answer.text)
                correct_flags.append(is_correct)
                energies.append(answer.energy_joules)
                latencies.append(answer.latency_ms)
                escalations.append(answer.escalation_count)
                stage_counts[answer.stage.name] = stage_counts.get(answer.stage.name, 0) + 1
                writer.writerow(
                    {
                        "router": router_name,
                        "query_id": ex.query_id,
                        "benchmark": ex.benchmark,
                        "subject": ex.subject,
                        "gold_answer": ex.gold_answer,
                        "stage_used": answer.stage.name,
                        "confidence": answer.confidence,
                        "energy_joules": answer.energy_joules,
                        "latency_ms": answer.latency_ms,
                        "escalations": answer.escalation_count,
                        "correct": is_correct,
                    }
                )
                csv_fh.flush()
                pbar.set_postfix(
                    acc=f"{sum(correct_flags) / len(correct_flags):.1%}",
                    E=f"{mean(energies):.1f}J",
                )

            summary[router_name] = {
                "n_examples": len(eval_examples),
                "accuracy": sum(correct_flags) / max(1, len(correct_flags)),
                "mean_energy_joules": mean(energies),
                "median_energy_joules": median(energies),
                "mean_latency_ms": mean(latencies),
                "median_latency_ms": median(latencies),
                "escalation_rate": sum(1 for e in escalations if e > 0) / max(1, len(escalations)),
                "stage_counts": stage_counts,
            }
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real-LLM Ollama pilot on GSM8K + MMLU.")
    parser.add_argument("--config", default="configs/ollama_pilot.yaml")
    parser.add_argument("--benchmarks", nargs="+", default=["gsm8k", "mmlu"])
    parser.add_argument("--limit", type=int, default=100, help="Examples per benchmark.")
    parser.add_argument("--output-dir", default="results/real_pilot")
    args = parser.parse_args()

    summary = run_pilot(
        config_path=args.config,
        benchmarks=tuple(args.benchmarks),
        limit_per_benchmark=args.limit,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
