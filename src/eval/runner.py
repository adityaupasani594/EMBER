"""Evaluation runner for routers and cascade policies."""

from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean, median
from typing import Callable, Iterable

import numpy as np

from src.eval.datasets import MixedQABenchmark, QAExample
from src.types import Answer, Query, StageID
from src.router.base import RoutingPolicy


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text.lower())).strip()


def _contains_alias(prediction: str, aliases: tuple[str, ...]) -> bool:
    normalized_prediction = _normalize(prediction)
    return any(_normalize(alias) in normalized_prediction for alias in aliases)


@dataclass(frozen=True)
class EvalRecord:
    dataset_name: str
    router_name: str
    seed: int
    query_id: str
    difficulty: str
    domain: str
    question: str
    gold_answer: str
    expected_stage: str
    predicted_answer: str
    stage_used: str
    confidence: float | None
    energy_joules: float
    latency_ms: float
    escalations: int
    correct: bool
    predicted_stage: str
    executed_stage: str
    escalation_occurred: bool


@dataclass(frozen=True)
class AggregateMetrics:
    dataset_name: str
    router_name: str
    seed: int
    n_examples: int
    accuracy: float
    mean_energy_joules: float
    median_energy_joules: float
    mean_latency_ms: float
    median_latency_ms: float
    escalation_rate: float
    mean_confidence: float
    stage_counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class EvaluationRun:
    dataset: MixedQABenchmark
    records: tuple[EvalRecord, ...]
    aggregates: tuple[AggregateMetrics, ...]
    pareto_energy: tuple[dict[str, float], ...]
    pareto_latency: tuple[dict[str, float], ...]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except Exception:
        pass


def _query(example: QAExample) -> Query:
    return Query(text=example.question, query_id=example.query_id, metadata={"difficulty": example.difficulty, "domain": example.domain})


def _prediction_correct(answer: Answer, example: QAExample) -> bool:
    return _contains_alias(answer.text, (example.gold_answer,) + example.aliases)


def evaluate_router(
    router: RoutingPolicy,
    dataset: MixedQABenchmark,
    *,
    router_name: str,
    seed: int,
) -> tuple[list[EvalRecord], AggregateMetrics]:
    set_seed(seed)
    records: list[EvalRecord] = []
    confidences: list[float] = []
    energies: list[float] = []
    latencies: list[float] = []
    correct_count = 0
    escalations_total = 0
    stage_counts: Counter[str] = Counter()

    for example in dataset.examples:
        answer = router.route(_query(example))
        confidence = answer.confidence
        if confidence is not None:
            confidences.append(confidence)
        energies.append(answer.energy_joules)
        latencies.append(answer.latency_ms)
        escalations_total += answer.escalation_count
        stage_counts[answer.stage.name] += 1
        correct = _prediction_correct(answer, example)
        correct_count += int(correct)
        
        predicted_stage = getattr(answer, "predicted_stage", answer.stage)
        executed_stage = getattr(answer, "executed_stage", answer.stage)
        escalation_occurred = getattr(answer, "escalation_occurred", answer.escalation_count > 0)
        
        pred_stage_name = predicted_stage.name if hasattr(predicted_stage, "name") else str(predicted_stage)
        exec_stage_name = executed_stage.name if hasattr(executed_stage, "name") else str(executed_stage)

        # Automated Consistency Audit for Cascade Router
        if hasattr(router, "stages") and router_name in ("cascade", "cascade_no_prediction", "cascade_no_gating"):
            tracker_records = router.budget.records
            
            # 1. Escalation rate counts actual additional model executions
            expected_escalation = int(escalation_occurred)
            if answer.escalation_count != expected_escalation:
                raise ValueError(
                    f"AUDIT FAILURE for query '{example.query_id}': "
                    f"escalation count is {answer.escalation_count}, but escalation_occurred is {escalation_occurred} "
                    f"(expected {expected_escalation})"
                )
            
            # 2. Check number of models executed matches records count
            expected_model_count = 2 if escalation_occurred else 1
            if len(tracker_records) != expected_model_count:
                raise ValueError(
                    f"AUDIT FAILURE for query '{example.query_id}': "
                    f"budget tracker has {len(tracker_records)} records, but expected {expected_model_count} "
                    f"(escalation_occurred is {escalation_occurred})"
                )
                
            # 3. Check that the executed stages match predicted/executed stage IDs
            if tracker_records[0].stage_id != int(predicted_stage):
                raise ValueError(
                    f"AUDIT FAILURE for query '{example.query_id}': "
                    f"first executed stage in budget is {tracker_records[0].stage_id}, "
                    f"but predicted_stage is {int(predicted_stage)}"
                )
            if escalation_occurred and tracker_records[1].stage_id != int(executed_stage):
                raise ValueError(
                    f"AUDIT FAILURE for query '{example.query_id}': "
                    f"second executed stage in budget is {tracker_records[1].stage_id}, "
                    f"but executed_stage is {int(executed_stage)}"
                )
                
            # 4. Check that only executed stages contribute to energy/latency
            expected_energy = sum(rec.energy_joules for rec in tracker_records)
            expected_latency = sum(rec.latency_ms for rec in tracker_records)
            
            if abs(answer.energy_joules - expected_energy) > 1e-9:
                raise ValueError(
                    f"AUDIT FAILURE for query '{example.query_id}': "
                    f"reported energy is {answer.energy_joules} J, expected sum of executed stages {expected_energy} J"
                )
            if abs(answer.latency_ms - expected_latency) > 1e-9:
                raise ValueError(
                    f"AUDIT FAILURE for query '{example.query_id}': "
                    f"reported latency is {answer.latency_ms} ms, expected sum of executed stages {expected_latency} ms"
                )
        
        records.append(
            EvalRecord(
                dataset_name=dataset.name,
                router_name=router_name,
                seed=seed,
                query_id=example.query_id,
                difficulty=example.difficulty,
                domain=example.domain,
                question=example.question,
                gold_answer=example.gold_answer,
                expected_stage=example.expected_stage.name,
                predicted_answer=answer.text,
                stage_used=answer.stage.name,
                confidence=confidence,
                energy_joules=answer.energy_joules,
                latency_ms=answer.latency_ms,
                escalations=answer.escalation_count,
                correct=correct,
                predicted_stage=pred_stage_name,
                executed_stage=exec_stage_name,
                escalation_occurred=escalation_occurred,
            )
        )

    n_examples = len(dataset.examples)
    aggregate = AggregateMetrics(
        dataset_name=dataset.name,
        router_name=router_name,
        seed=seed,
        n_examples=n_examples,
        accuracy=correct_count / n_examples if n_examples else 0.0,
        mean_energy_joules=mean(energies) if energies else 0.0,
        median_energy_joules=median(energies) if energies else 0.0,
        mean_latency_ms=mean(latencies) if latencies else 0.0,
        median_latency_ms=median(latencies) if latencies else 0.0,
        escalation_rate=escalations_total / n_examples if n_examples else 0.0,
        mean_confidence=mean(confidences) if confidences else 0.0,
        stage_counts=dict(stage_counts),
    )
    return records, aggregate


def compute_pareto_frontier(
    points: Iterable[dict[str, float]],
    *,
    cost_key: str = "energy_joules",
) -> list[dict[str, float]]:
    sorted_points = sorted(points, key=lambda point: (point[cost_key], -point["accuracy"]))
    frontier: list[dict[str, float]] = []
    best_accuracy = -1.0
    for point in sorted_points:
        if point["accuracy"] > best_accuracy:
            frontier.append(point)
            best_accuracy = point["accuracy"]
    return frontier


def evaluate_suite(
    dataset: MixedQABenchmark,
    router_factories: dict[str, Callable[[int], RoutingPolicy]],
    seeds: Iterable[int],
) -> EvaluationRun:
    all_records: list[EvalRecord] = []
    all_aggregates: list[AggregateMetrics] = []
    for seed in seeds:
        for router_name, factory in router_factories.items():
            router = factory(seed)
            records, aggregate = evaluate_router(router, dataset, router_name=router_name, seed=seed)
            all_records.extend(records)
            all_aggregates.append(aggregate)

    aggregate_points = [
        {
            "router_name": aggregate.router_name,
            "seed": float(aggregate.seed),
            "accuracy": aggregate.accuracy,
            "energy_joules": aggregate.mean_energy_joules,
            "latency_ms": aggregate.mean_latency_ms,
        }
        for aggregate in all_aggregates
    ]

    return EvaluationRun(
        dataset=dataset,
        records=tuple(all_records),
        aggregates=tuple(all_aggregates),
        pareto_energy=tuple(compute_pareto_frontier(aggregate_points, cost_key="energy_joules")),
        pareto_latency=tuple(compute_pareto_frontier(aggregate_points, cost_key="latency_ms")),
    )


def write_records_csv(records: Iterable[EvalRecord], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(EvalRecord.__dataclass_fields__.keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


def write_aggregates_json(aggregates: Iterable[AggregateMetrics], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump([asdict(aggregate) for aggregate in aggregates], handle, indent=2)


def write_pareto_json(points: Iterable[dict[str, float]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(list(points), handle, indent=2)
