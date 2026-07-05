from __future__ import annotations

import csv
import json
from pathlib import Path

from scripts.run_eval import build_router_factories, main as run_eval_main
from src.eval.datasets import load_mixed_difficulty_benchmark, split_mixed_difficulty_benchmark
from src.eval.runner import evaluate_suite
from src.router.eaar import build_eaar_router
from src.router.base import RoutingPolicy
from src.stages.base import BaseStage
from src.types import Answer, Query, StageID
from src.verifier.rule_based import RuleBasedVerifier


def test_mixed_benchmark_has_varied_difficulty() -> None:
    benchmark = load_mixed_difficulty_benchmark()
    difficulties = {example.difficulty for example in benchmark.examples}
    assert benchmark.name == "ember_mixed_qa_small"
    assert difficulties == {"easy", "medium", "hard"}
    assert len(benchmark.examples) >= 9


def test_evaluation_suite_produces_records_and_aggregates() -> None:
    benchmark = load_mixed_difficulty_benchmark()
    validation_examples, evaluation_examples = split_mixed_difficulty_benchmark(benchmark, seed=0)
    eval_benchmark = type(benchmark)(name=benchmark.name, description=benchmark.description, examples=evaluation_examples)
    run = evaluate_suite(eval_benchmark, build_router_factories(validation_examples), seeds=[0, 1])
    assert len(run.records) == len(evaluation_examples) * len(build_router_factories(validation_examples)) * 2
    assert len(run.aggregates) == len(build_router_factories(validation_examples)) * 2
    assert len(run.pareto_energy) >= 1
    assert len(run.pareto_latency) >= 1
    assert all(record.question and record.predicted_answer for record in run.records)


class CountingStage(BaseStage):
    def __init__(self, stage_id: StageID, answer_text: str, energy: float, latency: float) -> None:
        self._stage_id = stage_id
        self._answer_text = answer_text
        self._energy = energy
        self.calls = 0
        self._latency = latency

    @property
    def stage_id(self) -> StageID:
        return self._stage_id

    def generate(self, query: Query) -> Answer:
        self.calls += 1
        return Answer(
            text=self._answer_text,
            stage=self._stage_id,
            energy_joules=self._energy,
            latency_ms=self._latency,
        )


def test_eaar_selects_single_best_stage_without_traversal() -> None:
    stages = [
        CountingStage(StageID.REFLEX, "wrong", 0.01, 1.0),
        CountingStage(StageID.KNOWLEDGE, "correct answer", 0.02, 2.0),
        CountingStage(StageID.REASONING, "wrong", 0.03, 3.0),
    ]
    validation_examples = (
        type("Example", (), {"query_id": "v1", "question": "Validation question", "gold_answer": "correct answer", "aliases": tuple(), "difficulty": "medium", "domain": "general"})(),
        type("Example", (), {"query_id": "v2", "question": "Another validation question", "gold_answer": "correct answer", "aliases": tuple(), "difficulty": "medium", "domain": "general"})(),
    )
    router = build_eaar_router(
        stages=stages,
        validation_examples=validation_examples,  # type: ignore[arg-type]
        verifier=RuleBasedVerifier(),
        lambda_energy=0.10,
        lambda_latency=0.05,
        target_precision=0.50,
    )
    baseline_calls = [stage.calls for stage in stages]
    answer = router.route(Query(text="Please answer this", metadata={"difficulty": "medium", "domain": "general"}))
    assert answer.stage == StageID.KNOWLEDGE
    assert stages[1].calls == baseline_calls[1] + 1
    assert stages[0].calls == baseline_calls[0]
    assert stages[2].calls == baseline_calls[2]
    assert router.last_decision is not None
    assert router.last_decision.selected_stage == StageID.KNOWLEDGE
    assert router.last_decision.escalated is False


def test_run_eval_script_writes_outputs(tmp_path: Path) -> None:
    exit_code = run_eval_main(["--output-dir", str(tmp_path), "--seeds", "0"])
    assert exit_code == 0

    expected_files = [
        tmp_path / "records.csv",
        tmp_path / "aggregates.json",
        tmp_path / "pareto_energy.json",
        tmp_path / "pareto_latency.json",
        tmp_path / "summary.json",
        tmp_path / "figures" / "pareto_accuracy_energy.png",
        tmp_path / "figures" / "pareto_accuracy_latency.png",
        tmp_path / "figures" / "stage_breakdown.png",
    ]
    for path in expected_files:
        assert path.exists(), path

    with (tmp_path / "summary.json").open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    assert summary["n_records"] > 0
    assert summary["n_aggregates"] > 0

    with (tmp_path / "records.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
