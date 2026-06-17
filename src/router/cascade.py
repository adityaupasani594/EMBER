"""
src/router/cascade.py
---------------------
CascadeRouter: the sequential RoutingPolicy that walks the stage cascade,
accepting an answer when the ThresholdGate passes or escalating to the next
tier when it fails.

Paper reference: §2 (unconstrained objective)
    max_π  E[ U(q, ŷ) ] - λ_E·E[C_π(q)] - λ_L·E[L_π(q)] - λ_R·E[R_π(q)]

where the escalation-regret penalty is:
    R_π(q) = n_escalations(q)          (count of rejected stages)

and the unconstrained penalty is mixed in via λ_R from the config.

Architecture
------------
CascadeRouter accepts:
  - an ordered list of BaseStage objects (cheapest first)
  - a ThresholdGate that scores each (query, answer) pair
  - a BudgetTracker for accumulating C_π and L_π
  - lambda weights from configs/default.yaml for the regret penalty

On each call to route():
  1. Iterate stages in order.
  2. Call stage.generate(query) → candidate answer.
  3. Hand answer to BudgetTracker.record() (raises BudgetExceededError if over).
  4. Hand (query, answer) to ThresholdGate.check() → accept or escalate.
  5. If accepted → return answer (with escalation_count set).
  6. If rejected → BudgetTracker.record_escalation(); continue to next stage.
  7. If all stages exhausted → return the last answer with a warning.
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence

from src.budget import BudgetExceededError, BudgetTracker
from src.router.base import RoutingPolicy
from src.stages.base import BaseStage
from src.types import Answer, Query
from src.verifier.gate import ThresholdGate

logger = logging.getLogger(__name__)


class CascadeRouter(RoutingPolicy):
    """
    Sequential verifier-guided cascade router.

    Parameters
    ----------
    stages:
        Ordered sequence of BaseStage objects, cheapest (Stage 0) first.
        Must contain at least one stage.
    gate:
        ThresholdGate used to score and decide on each candidate answer.
    budget:
        BudgetTracker accumulating C_π(q) and L_π(q) for this query.
        Call ``budget.reset()`` between queries when reusing the router.
    lambda_regret:
        λ_R — the penalty weight for escalation regret in the unconstrained
        objective.  Used only for logging / bookkeeping here; optimisation
        is done offline against the policy's expected regret.
    raise_on_budget:
        If True (default), propagate BudgetExceededError when a stage's
        cost pushes the tracker over budget.  Set to False to return the
        best-so-far answer instead (graceful degradation mode).

    Example
    -------
    >>> router = CascadeRouter(stages=[s0, s1, s2, s3], gate=gate, budget=bt)
    >>> answer = router.route(query)
    """

    def __init__(
        self,
        stages: Sequence[BaseStage],
        gate: ThresholdGate,
        budget: BudgetTracker,
        lambda_regret: float = 0.20,
        raise_on_budget: bool = True,
    ) -> None:
        if not stages:
            raise ValueError("CascadeRouter requires at least one stage.")
        self._stages = list(stages)
        self._gate = gate
        self._budget = budget
        self._lambda_regret = lambda_regret
        self._raise_on_budget = raise_on_budget

    # ------------------------------------------------------------------
    # RoutingPolicy interface
    # ------------------------------------------------------------------

    def route(self, query: Query) -> Answer:
        """
        Execute the cascade and return the first accepted answer.

        Algorithm
        ---------
        For each stage s in order:
          1. Generate candidate answer ỹ_s = stage.generate(query).
          2. Record cost in BudgetTracker (raises BudgetExceededError if over).
          3. Score with ThresholdGate → accept or escalate.
          4. On accept: stamp escalation_count, log, return.
          5. On reject: increment escalation counter, continue.
        If all stages reject: return the last answer with a log warning.

        Raises
        ------
        BudgetExceededError
            If ``raise_on_budget=True`` and a stage's cost exceeds budget.
        """
        self._budget.reset()

        last_answer: Optional[Answer] = None
        n_escalations = 0

        for idx, stage in enumerate(self._stages):
            logger.debug(
                "CascadeRouter: trying stage %s (idx=%d) for query=%r",
                stage.stage_id.name,
                idx,
                query.text[:60],
            )

            answer = stage.generate(query)
            answer.escalation_count = n_escalations

            # --- Budget tracking (may raise BudgetExceededError) ---
            try:
                self._budget.record(answer)
            except BudgetExceededError:
                logger.warning(
                    "Budget exceeded at stage %s; "
                    "energy=%.4fJ latency=%.1fms",
                    stage.stage_id.name,
                    self._budget.total_energy_joules,
                    self._budget.total_latency_ms,
                )
                if self._raise_on_budget:
                    raise
                # Graceful degradation: return what we have.
                return last_answer or answer

            last_answer = answer

            # --- Verifier gate ---
            accepted = self._gate.check(query, answer)
            logger.debug(
                "Stage %s confidence=%.4f threshold=%.4f accepted=%s",
                stage.stage_id.name,
                answer.confidence or 0.0,
                self._gate.threshold_for_stage(stage.stage_id),
                accepted,
            )

            if accepted:
                regret_penalty = self._lambda_regret * n_escalations
                logger.info(
                    "CascadeRouter: accepted at stage %s "
                    "(escalations=%d, R_π=%.4f, "
                    "energy=%.4fJ, latency=%.1fms)",
                    stage.stage_id.name,
                    n_escalations,
                    regret_penalty,
                    self._budget.total_energy_joules,
                    self._budget.total_latency_ms,
                )
                return answer

            # Rejected — escalate
            n_escalations += 1
            self._budget.record_escalation()
            logger.debug(
                "Stage %s rejected (n_escalations now %d)",
                stage.stage_id.name,
                n_escalations,
            )

        # All stages exhausted without acceptance — return the last answer.
        logger.warning(
            "CascadeRouter: all %d stage(s) exhausted without acceptance. "
            "Returning last answer from stage %s.",
            len(self._stages),
            self._stages[-1].stage_id.name,
        )
        assert last_answer is not None  # guaranteed because stages non-empty
        return last_answer

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def stages(self) -> list[BaseStage]:
        """Ordered list of stages in this cascade."""
        return list(self._stages)

    @property
    def gate(self) -> ThresholdGate:
        return self._gate

    @property
    def budget(self) -> BudgetTracker:
        return self._budget

    @property
    def lambda_regret(self) -> float:
        """λ_R escalation-regret penalty weight."""
        return self._lambda_regret

    def __repr__(self) -> str:
        stage_names = [s.stage_id.name for s in self._stages]
        return (
            f"CascadeRouter("
            f"stages={stage_names}, "
            f"lambda_regret={self._lambda_regret})"
        )
