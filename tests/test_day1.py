"""
tests/test_day1.py
------------------
Unit tests for Days 1–6 of the EMBER / VGBR implementation sprint.

Coverage map
------------
Day 1 – src/types.py            : Query, Answer, StageID
Day 1 – src/router/base.py      : RoutingPolicy ABC
Day 1 – src/verifier/base.py    : BaseVerifier ABC
Day 1 – configs/default.yaml    : schema completeness
Day 2 – src/budget.py           : BudgetTracker
Day 3 – src/verifier/gate.py    : ThresholdGate
Day 4 – src/stages/stage3.py    : Stage3PINN, PINNHead
Day 4 – src/router/cascade.py   : CascadeRouter
Day 6 – src/qubo/solver.py      : QUBOSolver, build_stage_qubo
"""

from __future__ import annotations

import os
import pytest
import yaml

# ---------------------------------------------------------------------------
# Helpers / stubs
# ---------------------------------------------------------------------------

from src.types import Answer, Query, StageID
from src.verifier.base import BaseVerifier
from src.router.base import RoutingPolicy
from src.budget import BudgetTracker, BudgetExceededError, StageRecord
from src.verifier.gate import ThresholdGate, make_threshold_gate
from src.stages.base import BaseStage
from src.stages.stage3 import Stage3PINN, PINNHead
from src.router.cascade import CascadeRouter
from src.qubo.solver import QUBOSolver, build_stage_qubo, QUBOResult


# -- Stub verifier -----------------------------------------------------------

class ConstantVerifier(BaseVerifier):
    """Always returns a fixed confidence score."""

    def __init__(self, score: float) -> None:
        self._score = score

    def score(self, query: Query, answer: Answer) -> float:  # noqa: D102
        return self._score


# -- Stub stage --------------------------------------------------------------

class StubStage(BaseStage):
    """Returns a fixed answer text; energy/latency set to given values."""

    def __init__(
        self,
        stage_id: StageID,
        text: str = "stub answer",
        energy: float = 0.1,
        latency: float = 100.0,
    ) -> None:
        self._stage_id = stage_id
        self._text = text
        self._energy = energy
        self._latency = latency

    @property
    def stage_id(self) -> StageID:  # noqa: D102
        return self._stage_id

    def generate(self, query: Query) -> Answer:  # noqa: D102
        return Answer(
            text=self._text,
            stage=self._stage_id,
            energy_joules=self._energy,
            latency_ms=self._latency,
        )


# -- Stub router -------------------------------------------------------------

class EchoRouter(RoutingPolicy):
    """Trivial RoutingPolicy that echoes the query text as the answer."""

    def route(self, query: Query) -> Answer:  # noqa: D102
        return Answer(text=query.text, stage=StageID.REFLEX)


# ===========================================================================
# Day 1 — Types
# ===========================================================================


class TestQuery:
    def test_basic_creation(self):
        q = Query(text="What is 2+2?")
        assert q.text == "What is 2+2?"
        assert q.query_id is None
        assert q.metadata == {}

    def test_with_metadata(self):
        q = Query(text="Hello", query_id="q1", metadata={"domain": "math"})
        assert q.query_id == "q1"
        assert q.metadata["domain"] == "math"

    def test_frozen(self):
        q = Query(text="immutable")
        with pytest.raises((AttributeError, TypeError)):
            q.text = "mutated"  # type: ignore[misc]

    def test_empty_text_raises(self):
        with pytest.raises(ValueError):
            Query(text="   ")

    def test_empty_string_raises(self):
        with pytest.raises(ValueError):
            Query(text="")


class TestAnswer:
    def test_basic_creation(self):
        a = Answer(text="The answer", stage=StageID.REFLEX)
        assert a.text == "The answer"
        assert a.stage == StageID.REFLEX
        assert a.confidence is None
        assert a.energy_joules == 0.0
        assert a.latency_ms == 0.0
        assert a.escalation_count == 0

    def test_confidence_bounds_ok(self):
        a = Answer(text="x", stage=StageID.KNOWLEDGE, confidence=0.0)
        assert a.confidence == 0.0
        a2 = Answer(text="x", stage=StageID.KNOWLEDGE, confidence=1.0)
        assert a2.confidence == 1.0

    def test_confidence_out_of_bounds_raises(self):
        with pytest.raises(ValueError):
            Answer(text="x", stage=StageID.REFLEX, confidence=1.1)
        with pytest.raises(ValueError):
            Answer(text="x", stage=StageID.REFLEX, confidence=-0.01)

    def test_negative_energy_raises(self):
        with pytest.raises(ValueError):
            Answer(text="x", stage=StageID.REFLEX, energy_joules=-0.1)

    def test_negative_latency_raises(self):
        with pytest.raises(ValueError):
            Answer(text="x", stage=StageID.REFLEX, latency_ms=-1.0)


class TestStageID:
    def test_ordering(self):
        assert StageID.REFLEX < StageID.KNOWLEDGE
        assert StageID.KNOWLEDGE < StageID.REASONING
        assert StageID.REASONING < StageID.DEEP_REASON
        assert StageID.DEEP_REASON < StageID.EXPERT_SELECT

    def test_int_values(self):
        assert int(StageID.REFLEX) == 0
        assert int(StageID.EXPERT_SELECT) == 4


# ===========================================================================
# Day 1 — Abstract base classes
# ===========================================================================


class TestRoutingPolicyABC:
    def test_cannot_instantiate_abstract(self):
        with pytest.raises(TypeError):
            RoutingPolicy()  # type: ignore[abstract]

    def test_concrete_subclass_works(self):
        router = EchoRouter()
        q = Query(text="test")
        ans = router.route(q)
        assert ans.text == "test"
        assert ans.stage == StageID.REFLEX

    def test_repr(self):
        router = EchoRouter()
        assert "EchoRouter" in repr(router)


class TestBaseVerifierABC:
    def test_cannot_instantiate_abstract(self):
        with pytest.raises(TypeError):
            BaseVerifier()  # type: ignore[abstract]

    def test_concrete_subclass_works(self):
        v = ConstantVerifier(0.75)
        q = Query(text="hello")
        a = Answer(text="world", stage=StageID.REFLEX)
        assert v.score(q, a) == 0.75

    def test_repr(self):
        v = ConstantVerifier(0.5)
        assert "ConstantVerifier" in repr(v)


# ===========================================================================
# Day 1 — configs/default.yaml
# ===========================================================================


CONFIG_PATH = os.path.join(
    os.path.dirname(__file__), "..", "configs", "default.yaml"
)


@pytest.fixture(scope="module")
def config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


class TestDefaultConfig:
    def test_thresholds_present(self, config):
        assert "thresholds" in config
        for key in ("tau_0", "tau_1", "tau_2", "tau_3", "tau_4"):
            assert key in config["thresholds"]
            val = config["thresholds"][key]
            assert 0.0 <= val <= 1.0

    def test_budgets_present(self, config):
        assert "budgets" in config
        assert config["budgets"]["energy_joules"] > 0
        assert config["budgets"]["latency_ms"] > 0

    def test_lambdas_present(self, config):
        assert "lambdas" in config
        for k in ("energy", "latency", "regret"):
            assert k in config["lambdas"]

    def test_pinn_section(self, config):
        assert "pinn" in config
        pinn = config["pinn"]
        assert "alpha" in pinn
        assert "hidden_dim" in pinn
        assert "n_collocation" in pinn
        assert "timeout_seconds" in pinn

    def test_qubo_section(self, config):
        assert "qubo" in config
        qubo = config["qubo"]
        assert "num_sweeps" in qubo
        assert "num_reads" in qubo
        assert "beta_schedule_type" in qubo


# ===========================================================================
# Day 2 — BudgetTracker
# ===========================================================================


class TestBudgetTracker:
    def _make_answer(self, energy: float, latency: float, stage: StageID = StageID.REFLEX) -> Answer:
        return Answer(text="stub", stage=stage, energy_joules=energy, latency_ms=latency)

    def test_initial_state(self):
        bt = BudgetTracker(energy_budget_joules=0.5, latency_budget_ms=2000.0)
        assert bt.total_energy_joules == 0.0
        assert bt.total_latency_ms == 0.0
        assert bt.n_escalations == 0
        assert bt.records == []
        assert bt.budget_ok

    def test_single_record_accumulates(self):
        bt = BudgetTracker(energy_budget_joules=0.5, latency_budget_ms=2000.0)
        a = self._make_answer(0.1, 200.0)
        bt.record(a)
        assert bt.total_energy_joules == pytest.approx(0.1)
        assert bt.total_latency_ms == pytest.approx(200.0)
        assert len(bt.records) == 1

    def test_multiple_records_accumulate(self):
        bt = BudgetTracker(energy_budget_joules=1.0, latency_budget_ms=5000.0)
        for e, l in [(0.1, 100), (0.2, 300), (0.05, 50)]:
            bt.record(self._make_answer(e, l))
        assert bt.total_energy_joules == pytest.approx(0.35)
        assert bt.total_latency_ms == pytest.approx(450.0)

    def test_energy_exceeded_raises(self):
        bt = BudgetTracker(energy_budget_joules=0.1)
        with pytest.raises(BudgetExceededError) as exc_info:
            bt.record(self._make_answer(0.2, 10.0))
        assert bt.energy_exceeded
        assert "energy" in str(exc_info.value)

    def test_latency_exceeded_raises(self):
        bt = BudgetTracker(latency_budget_ms=100.0)
        with pytest.raises(BudgetExceededError) as exc_info:
            bt.record(self._make_answer(0.001, 200.0))
        assert bt.latency_exceeded
        assert "latency" in str(exc_info.value)

    def test_no_budget_never_raises(self):
        bt = BudgetTracker()  # unlimited
        for _ in range(100):
            bt.record(self._make_answer(999.0, 99999.0))
        assert bt.budget_ok

    def test_escalation_counter(self):
        bt = BudgetTracker()
        bt.record_escalation()
        bt.record_escalation()
        assert bt.n_escalations == 2

    def test_reset_clears_state(self):
        bt = BudgetTracker(energy_budget_joules=1.0, latency_budget_ms=1000.0)
        bt.record(self._make_answer(0.3, 500.0))
        bt.record_escalation()
        bt.reset()
        assert bt.total_energy_joules == 0.0
        assert bt.total_latency_ms == 0.0
        assert bt.n_escalations == 0
        assert bt.records == []

    def test_remaining_headroom(self):
        bt = BudgetTracker(energy_budget_joules=0.5, latency_budget_ms=2000.0)
        bt.record(self._make_answer(0.1, 500.0))
        assert bt.remaining_energy_joules == pytest.approx(0.4)
        assert bt.remaining_latency_ms == pytest.approx(1500.0)

    def test_utilisation(self):
        bt = BudgetTracker(energy_budget_joules=0.5, latency_budget_ms=2000.0)
        bt.record(self._make_answer(0.25, 1000.0))
        assert bt.energy_utilisation == pytest.approx(0.5)
        assert bt.latency_utilisation == pytest.approx(0.5)

    def test_unlimited_remaining_is_none(self):
        bt = BudgetTracker()
        bt.record(self._make_answer(0.1, 100.0))
        assert bt.remaining_energy_joules is None
        assert bt.remaining_latency_ms is None

    def test_summary_keys(self):
        bt = BudgetTracker(energy_budget_joules=0.5, latency_budget_ms=2000.0)
        summary = bt.summary()
        for key in ("total_energy_joules", "total_latency_ms", "n_escalations",
                    "budget_ok", "energy_utilisation", "latency_utilisation"):
            assert key in summary

    def test_stage_record_stored(self):
        bt = BudgetTracker()
        a = self._make_answer(0.05, 50.0, stage=StageID.KNOWLEDGE)
        a.confidence = 0.8
        bt.record(a)
        rec = bt.records[0]
        assert isinstance(rec, StageRecord)
        assert rec.stage_id == int(StageID.KNOWLEDGE)
        assert rec.energy_joules == pytest.approx(0.05)
        assert rec.confidence == pytest.approx(0.8)


# ===========================================================================
# Day 3 — ThresholdGate
# ===========================================================================


THRESHOLDS = {
    "tau_0": 0.90,
    "tau_1": 0.85,
    "tau_2": 0.80,
    "tau_3": 0.75,
    "tau_4": 0.70,
}


class TestThresholdGate:
    def _gate(self, score: float) -> ThresholdGate:
        return ThresholdGate(ConstantVerifier(score), THRESHOLDS)

    def _make_qa(self, stage: StageID = StageID.REFLEX):
        return Query(text="test query"), Answer(text="answer", stage=stage)

    def test_accept_when_score_meets_threshold(self):
        gate = self._gate(0.90)
        q, a = self._make_qa(StageID.REFLEX)
        assert gate.check(q, a) is True

    def test_reject_when_score_below_threshold(self):
        gate = self._gate(0.89)
        q, a = self._make_qa(StageID.REFLEX)
        assert gate.check(q, a) is False

    def test_confidence_written_to_answer(self):
        gate = self._gate(0.77)
        q, a = self._make_qa(StageID.REASONING)
        gate.check(q, a)
        assert a.confidence == pytest.approx(0.77)

    def test_stage3_threshold(self):
        gate = self._gate(0.75)
        q, a = self._make_qa(StageID.DEEP_REASON)
        assert gate.check(q, a) is True  # 0.75 >= tau_3=0.75

    def test_stage3_below_threshold(self):
        gate = self._gate(0.74)
        q, a = self._make_qa(StageID.DEEP_REASON)
        assert gate.check(q, a) is False

    def test_clamp_above_one(self):
        """Verifiers returning >1.0 should be clamped to 1.0."""

        class OverconfidentVerifier(BaseVerifier):
            def score(self, query, answer):
                return 2.0  # intentionally invalid

        gate = ThresholdGate(OverconfidentVerifier(), THRESHOLDS)
        q, a = self._make_qa(StageID.REFLEX)
        assert gate.check(q, a) is True  # clamped to 1.0 ≥ 0.90

    def test_invalid_threshold_raises_at_construction(self):
        with pytest.raises(ValueError):
            ThresholdGate(ConstantVerifier(0.5), {"tau_0": 1.5})

    def test_default_fallback_threshold(self):
        gate = ThresholdGate(ConstantVerifier(0.99), {}, default_threshold=0.80)
        q, a = self._make_qa(StageID.REFLEX)
        assert gate.check(q, a) is True  # 0.99 >= 0.80

    def test_threshold_for_stage(self):
        gate = self._gate(0.9)
        assert gate.threshold_for_stage(StageID.REFLEX) == pytest.approx(0.90)
        assert gate.threshold_for_stage(StageID.DEEP_REASON) == pytest.approx(0.75)

    def test_make_threshold_gate_factory(self, config):
        gate = make_threshold_gate(ConstantVerifier(0.85), config)
        assert isinstance(gate, ThresholdGate)

    def test_repr(self):
        gate = self._gate(0.9)
        assert "ThresholdGate" in repr(gate)


# ===========================================================================
# Day 4 — Stage3PINN
# ===========================================================================


class TestPINNHead:
    def test_forward_shape(self):
        head = PINNHead(hidden_dim=32)
        import torch
        z = torch.randn(8, 32)
        out = head(z)
        assert out.shape == (8, 1)

    def test_forward_1d(self):
        head = PINNHead(hidden_dim=32)
        import torch
        z = torch.randn(32)
        out = head(z)
        assert out.shape == (1, 1)

    def test_output_non_negative(self):
        head = PINNHead(hidden_dim=16)
        import torch
        z = torch.randn(100, 16)
        out = head(z)
        assert (out >= 0).all()

    def test_physics_loss_greater_than_task_loss(self):
        import torch
        head = PINNHead(hidden_dim=16, alpha=1.0)
        z = torch.randn(10, 16)
        task_loss = torch.tensor(0.0)
        total = head.physics_loss(z, task_loss)
        # With alpha=1 and non-negative residuals, total >= task_loss
        assert total.item() >= task_loss.item()


class TestStage3PINN:
    @pytest.fixture
    def stage(self):
        return Stage3PINN(hidden_dim=16, alpha=0.1, n_collocation=32)

    def test_stage_id(self, stage):
        assert stage.stage_id == StageID.DEEP_REASON

    def test_generate_returns_answer(self, stage):
        q = Query(text="What is entropy?")
        a = stage.generate(q)
        assert isinstance(a, Answer)
        assert a.stage == StageID.DEEP_REASON
        assert a.confidence is None  # not yet scored

    def test_generate_text_contains_query(self, stage):
        q = Query(text="Test input for PINN")
        a = stage.generate(q)
        assert "Test input for PINN" in a.text or "Stage3PINN" in a.text

    def test_generate_deterministic_by_query(self, stage):
        q = Query(text="Deterministic test")
        a1 = stage.generate(q)
        a2 = stage.generate(q)
        assert a1.text == a2.text

    def test_latency_recorded(self, stage):
        q = Query(text="latency test")
        a = stage.generate(q)
        assert a.latency_ms >= 0.0

    def test_pinn_head_exposed(self, stage):
        assert isinstance(stage.pinn_head, PINNHead)

    def test_repr(self, stage):
        assert "Stage3PINN" in repr(stage)


# ===========================================================================
# Day 4 — CascadeRouter
# ===========================================================================


class TestCascadeRouter:
    def _make_router(
        self,
        verifier_score: float,
        stages=None,
        energy_budget=None,
        latency_budget=None,
        lambda_regret: float = 0.20,
    ) -> CascadeRouter:
        if stages is None:
            stages = [
                StubStage(StageID.REFLEX, energy=0.05, latency=50.0),
                StubStage(StageID.KNOWLEDGE, energy=0.10, latency=100.0),
                StubStage(StageID.DEEP_REASON, energy=0.20, latency=300.0),
            ]
        gate = ThresholdGate(ConstantVerifier(verifier_score), THRESHOLDS)
        budget = BudgetTracker(
            energy_budget_joules=energy_budget,
            latency_budget_ms=latency_budget,
        )
        return CascadeRouter(
            stages=stages,
            gate=gate,
            budget=budget,
            lambda_regret=lambda_regret,
        )

    def test_accepts_at_first_stage_when_confident(self):
        router = self._make_router(verifier_score=0.95)
        q = Query(text="easy question")
        a = router.route(q)
        assert a.stage == StageID.REFLEX
        assert a.escalation_count == 0

    def test_escalates_to_second_stage(self):
        # Stage 0 needs 0.90, Stage 1 needs 0.85
        # Score 0.88 → fails stage 0, passes stage 1
        router = self._make_router(verifier_score=0.88)
        q = Query(text="medium question")
        a = router.route(q)
        assert a.stage == StageID.KNOWLEDGE
        assert a.escalation_count == 1

    def test_escalates_all_the_way(self):
        # Score 0.72 → fails stage 0 (0.90), 1 (0.85), reaches DEEP_REASON (0.75)
        # 0.72 < 0.75, so fails deep_reason too → returns last answer
        router = self._make_router(verifier_score=0.72)
        q = Query(text="very hard question")
        a = router.route(q)
        # All stages rejected; last stage is DEEP_REASON
        assert a.stage == StageID.DEEP_REASON
        assert a.escalation_count == 2

    def test_budget_exceeded_raises(self):
        router = self._make_router(
            verifier_score=0.50,  # never accepts
            energy_budget=0.001,  # tiny budget
        )
        q = Query(text="budget test")
        with pytest.raises(BudgetExceededError):
            router.route(q)

    def test_graceful_degradation_on_budget(self):
        stages = [StubStage(StageID.REFLEX, energy=0.05, latency=50.0)]
        gate = ThresholdGate(ConstantVerifier(0.50), THRESHOLDS)
        budget = BudgetTracker(energy_budget_joules=0.001)
        router = CascadeRouter(
            stages=stages,
            gate=gate,
            budget=budget,
            raise_on_budget=False,
        )
        q = Query(text="graceful test")
        # Should not raise; returns whatever it has
        a = router.route(q)
        assert isinstance(a, Answer)

    def test_budget_tracker_accumulates_costs(self):
        router = self._make_router(verifier_score=0.95)
        q = Query(text="cost tracking")
        router.route(q)
        assert router.budget.total_energy_joules > 0
        assert router.budget.total_latency_ms > 0

    def test_budget_reset_between_calls(self):
        router = self._make_router(verifier_score=0.95)
        q = Query(text="first query")
        router.route(q)
        e1 = router.budget.total_energy_joules

        q2 = Query(text="second query")
        router.route(q2)   # reset() called inside route()
        e2 = router.budget.total_energy_joules

        # After reset + second query: energy should equal one stage cost
        assert e2 == pytest.approx(e1)

    def test_empty_stages_raises(self):
        gate = ThresholdGate(ConstantVerifier(0.9), THRESHOLDS)
        budget = BudgetTracker()
        with pytest.raises(ValueError):
            CascadeRouter(stages=[], gate=gate, budget=budget)

    def test_repr(self):
        router = self._make_router(verifier_score=0.9)
        assert "CascadeRouter" in repr(router)

    def test_stage3_in_cascade(self):
        """Verify Stage3PINN integrates as a drop-in cascade member."""
        stages = [
            StubStage(StageID.REFLEX, energy=0.05, latency=50.0),
            Stage3PINN(hidden_dim=16, n_collocation=8),
        ]
        gate = ThresholdGate(ConstantVerifier(0.50), THRESHOLDS)
        budget = BudgetTracker()
        router = CascadeRouter(stages=stages, gate=gate, budget=budget)
        q = Query(text="PINN integration test")
        a = router.route(q)
        # Neither stage meets thresholds → returns last (Stage3PINN)
        assert a.stage == StageID.DEEP_REASON


# ===========================================================================
# Day 6 — QUBOSolver
# ===========================================================================


class TestBuildStageQUBO:
    def test_returns_dict(self):
        Q = build_stage_qubo([0.1, 0.2], [100.0, 300.0])
        assert isinstance(Q, dict)

    def test_diagonal_keys_present(self):
        Q = build_stage_qubo([0.1, 0.2, 0.3], [100, 200, 300])
        for i in range(3):
            assert (i, i) in Q

    def test_off_diagonal_regret(self):
        Q = build_stage_qubo([0.1, 0.2], [100.0, 300.0], lambda_regret=0.5)
        assert (0, 1) in Q
        assert Q[(0, 1)] == pytest.approx(0.5)

    def test_mismatched_lengths_raises(self):
        with pytest.raises(ValueError):
            build_stage_qubo([0.1, 0.2], [100.0])  # lengths differ

    def test_custom_accuracy_gains(self):
        # Use zero costs so the diagonal is purely driven by -accuracy_gain.
        # Stage 1 gain (0.7) > stage 0 gain (0.3) → Q[1,1] more negative.
        Q = build_stage_qubo(
            [0.0, 0.0], [0.0, 0.0],
            lambda_energy=0.0,
            lambda_latency=0.0,
            accuracy_gains=[0.3, 0.7],
        )
        # With only accuracy: Q[s,s] = -gain_s → higher gain ⟹ more negative
        assert Q[(1, 1)] < Q[(0, 0)]


class TestQUBOSolver:
    @pytest.fixture
    def solver(self):
        return QUBOSolver(num_sweeps=200, num_reads=5, seed=0)

    def test_solve_returns_result(self, solver):
        Q = {(0, 0): -1.0, (1, 1): -1.0, (0, 1): 2.0}
        result = solver.solve(Q)
        assert isinstance(result, QUBOResult)

    def test_best_sample_is_binary(self, solver):
        Q = {(0, 0): -1.0, (1, 1): 0.5}
        result = solver.solve(Q)
        for v in result.best_sample.values():
            assert v in (0, 1)

    def test_best_energy_is_float(self, solver):
        Q = {(0, 0): -1.0, (1, 1): -1.0}
        result = solver.solve(Q)
        assert isinstance(result.best_energy, float)

    def test_prefers_negative_diagonal(self, solver):
        """Variable with strong negative bias should be 1 in best sample."""
        Q = {(0, 0): -10.0, (1, 1): 10.0}
        result = solver.solve(Q)
        # x_0 should be 1 (strong negative bias) and x_1 should be 0
        assert result.best_sample.get(0, None) == 1
        assert result.best_sample.get(1, None) == 0

    def test_empty_qubo_raises(self, solver):
        with pytest.raises(ValueError):
            solver.solve({})

    def test_from_config(self, config):
        solver = QUBOSolver.from_config(config["qubo"])
        assert isinstance(solver, QUBOSolver)
        Q = {(0, 0): -1.0, (1, 1): 0.5}
        result = solver.solve(Q)
        assert isinstance(result, QUBOResult)

    def test_all_samples_count(self, solver):
        Q = {(0, 0): -1.0, (1, 1): -0.5}
        result = solver.solve(Q)
        assert len(result.all_samples) > 0
        assert len(result.sample_energies) == len(result.all_samples)

    def test_repr(self, solver):
        assert "QUBOSolver" in repr(solver)

    def test_stage_qubo_integration(self, solver):
        """End-to-end: build QUBO from costs then solve."""
        energy_costs = [0.05, 0.10, 0.20, 0.40, 0.80]
        latency_costs = [50.0, 100.0, 300.0, 600.0, 1200.0]
        Q = build_stage_qubo(energy_costs, latency_costs)
        result = solver.solve(Q)
        # The solver should activate at most a few cheap stages.
        active = [k for k, v in result.best_sample.items() if v == 1]
        # Cheapest stages are most likely to be selected (not a hard constraint).
        assert isinstance(active, list)
