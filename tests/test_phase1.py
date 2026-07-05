from __future__ import annotations

import pytest

from src.baselines import AlwaysLargestModelRouter, FixedThresholdRouter, RandomStageRouter
from src.budget import BudgetTracker
from src.experts import Stage4ExpertSelection
from src.pipeline import build_canonical_pipeline, build_canonical_stages, route_query
from src.router.cascade import CascadeRouter
from src.stages import Stage0Reflex, Stage1Knowledge, Stage2Reasoning, Stage3PINN
from src.types import Answer, Query, StageID
from src.verifier.base import BaseVerifier


class RejectingVerifier(BaseVerifier):
    def score(self, query: Query, answer: Answer) -> float:
        return 0.0


class TestConcreteStages:
    def test_reflex_stage_populates_costs(self):
        stage = Stage0Reflex()
        answer = stage.generate(Query(text="Explain entropy"))
        assert answer.stage == StageID.REFLEX
        assert answer.energy_joules > 0
        assert answer.latency_ms > 0
        assert answer.confidence is None

    def test_knowledge_stage_mentions_domain(self):
        stage = Stage1Knowledge()
        answer = stage.generate(Query(text="How does physics energy conservation work?"))
        assert answer.stage == StageID.KNOWLEDGE
        assert "Knowledge" in answer.text
        assert answer.energy_joules > 0
        assert answer.latency_ms > 0

    def test_reasoning_stage_is_deterministic(self):
        stage = Stage2Reasoning()
        query = Query(text="Why is the sky blue?")
        first = stage.generate(query)
        second = stage.generate(query)
        assert first.text == second.text
        assert first.stage == StageID.REASONING

    def test_expert_stage_selects_domain_expert(self):
        stage = Stage4ExpertSelection()
        answer = stage.generate(Query(text="Solve this physics entropy question"))
        assert answer.stage == StageID.EXPERT_SELECT
        assert "ExpertSelect" in answer.text
        assert answer.energy_joules > 0
        assert answer.latency_ms > 0


class TestBaselineRouters:
    def test_always_largest_model_router_uses_final_stage(self):
        router = AlwaysLargestModelRouter()
        answer = router.route(Query(text="Which stage wins?"))
        assert answer.stage == StageID.EXPERT_SELECT
        assert answer.confidence is not None

    def test_random_stage_router_is_seeded(self):
        first = RandomStageRouter(seed=7).route(Query(text="Random route"))
        second = RandomStageRouter(seed=7).route(Query(text="Random route"))
        assert first.stage == second.stage

    def test_fixed_threshold_router_early_exits(self):
        router = FixedThresholdRouter(
            thresholds={0: 0.95, 1: 0.20, 2: 0.20, 3: 0.20, 4: 0.20}
        )
        answer = router.route(Query(text="A domain-specific question"))
        assert answer.stage in {StageID.KNOWLEDGE, StageID.REASONING, StageID.DEEP_REASON, StageID.EXPERT_SELECT}
        assert answer.confidence is not None


class TestCanonicalPipeline:
    def test_default_pipeline_routes_query(self):
        result = route_query("What is the capital of France?")
        assert isinstance(result, Answer)
        assert result.energy_joules > 0
        assert result.latency_ms > 0
        assert result.confidence is not None

    def test_full_cascade_populates_confidence_and_costs(self):
        pipeline = build_canonical_pipeline()
        router = CascadeRouter(
            stages=pipeline.stages,
            gate=pipeline.gate,
            budget=BudgetTracker(energy_budget_joules=10.0, latency_budget_ms=10000.0),
        )
        answer = router.route(Query(text="How does entropy relate to heat in physics?"))
        assert answer.energy_joules > 0
        assert answer.latency_ms > 0
        assert answer.confidence is not None

    def test_router_reaches_expert_on_rejection(self):
        pipeline = build_canonical_pipeline()
        rejecting_gate = pipeline.gate.__class__(RejectingVerifier(), pipeline.gate.thresholds)
        router = CascadeRouter(
            stages=pipeline.stages,
            gate=rejecting_gate,
            budget=BudgetTracker(energy_budget_joules=10.0, latency_budget_ms=10000.0),
        )
        answer = router.route(Query(text="Hard physics question requiring all stages"))
        assert answer.stage == StageID.EXPERT_SELECT
        assert answer.confidence == 0.0
        assert answer.energy_joules > 0
        assert answer.latency_ms > 0
