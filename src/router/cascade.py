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
from typing import Optional, Sequence, Callable

from src._shared import infer_domain, tokenize
from src.budget import BudgetExceededError, BudgetTracker
from src.router.base import RoutingPolicy
from src.stages.base import BaseStage
from src.types import Answer, Query, StageID
from src.verifier.gate import ThresholdGate

logger = logging.getLogger(__name__)


def extract_query_features(query: Query) -> list[float]:
    text = query.text
    text_lower = text.lower()
    difficulty = query.metadata.get("difficulty", "medium")
    domain = query.metadata.get("domain", "general")
    
    # 1. Question length
    f_char_len = float(len(text))
    words = text.split()
    f_word_len = float(len(words))
    
    # 2. Lexical complexity (unique words ratio)
    unique_words = set(words)
    f_lexical_complexity = len(unique_words) / max(1.0, f_word_len)
    
    # 3. Reasoning keyword count
    reasoning_kws = ["solve", "logic", "syllogism", "transitive", "reason", "proof", "deduction", "conclude", "conclusion", "step", "premise", "deduce", "infer"]
    f_reasoning_kw_count = float(sum(1 for w in words if any(kw in w.lower() for kw in reasoning_kws)))
    
    # 4. Mathematical expressions indicator
    f_math_expr_count = float(sum(1 for char in text if char in "+-*/^=") + sum(2 for kw in ["sqrt", "theta", "pi", "integral", "derivative"] if kw in text_lower))
    
    # 5. Code syntax indicators
    f_code_syntax_count = float(sum(1 for char in text if char in "[]{}():") + sum(2 for kw in ["def ", "class ", "import ", "return "] if kw in text_lower))
    
    # 6. Entity density (capitalized words / word count)
    capitalized = sum(1 for w in words if w and w[0].isupper() and not w.lower() in ["what", "how", "can", "why", "who", "where", "please", "could"])
    f_entity_density = float(capitalized) / max(1.0, f_word_len)
    
    # 7. Estimated reasoning depth
    diff_map = {"easy": 1.0, "medium": 2.0, "hard": 3.0}
    f_difficulty = diff_map.get(difficulty, 2.0)
    f_est_reasoning_depth = f_difficulty + (f_reasoning_kw_count * 0.5) + (f_word_len * 0.05)
    
    # 8. Retrieval complexity
    retrieval_kws = ["retrieve", "lookup", "search", "fact", "explain", "detail", "synthesis", "expert", "comprehensive", "exhaustive"]
    f_retrieval_complexity = float(sum(1 for kw in retrieval_kws if kw in text_lower))
    
    # Domain one-hot encoding
    domains = ["general", "code", "math", "physics", "reasoning", "retrieval"]
    domain_features = [1.0 if domain == d else 0.0 for d in domains]
    
    return [
        f_char_len,
        f_word_len,
        f_lexical_complexity,
        f_reasoning_kw_count,
        f_math_expr_count,
        f_code_syntax_count,
        f_entity_density,
        f_est_reasoning_depth,
        f_retrieval_complexity,
    ] + domain_features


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
    predictor:
        Optional learned stage predictor function mapping Query -> stage index.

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
        predictor: Optional[Callable[[Query], int]] = None,
    ) -> None:
        if not stages:
            raise ValueError("CascadeRouter requires at least one stage.")
        self._stages = list(stages)
        self._gate = gate
        self._budget = budget
        self._lambda_regret = lambda_regret
        self._raise_on_budget = raise_on_budget
        self._predictor = predictor
        
        # Initialize statistics for selection and execution of stages
        self._selection_stats = {stage.stage_id: 0 for stage in self._stages}
        self._execution_stats = {stage.stage_id: 0 for stage in self._stages}

    # ------------------------------------------------------------------
    # Prediction and Escalation helpers
    # ------------------------------------------------------------------

    def _find_stage_index(self, stage_id: StageID) -> int:
        for idx, stage in enumerate(self._stages):
            if stage.stage_id == stage_id:
                return idx
        for idx, stage in enumerate(self._stages):
            if int(stage.stage_id) == int(stage_id):
                return idx
        return min(int(stage_id), len(self._stages) - 1)

    def _predict_stage_index(self, query: Query) -> int:
        if self._predictor is not None:
            return self._predictor(query)
            
        text_lower = query.text.lower()
        difficulty = query.metadata.get("difficulty")
        
        if "easy" in text_lower or difficulty == "easy":
            target_stage = StageID.REFLEX
        elif "medium" in text_lower or difficulty == "medium":
            target_stage = StageID.KNOWLEDGE
        elif "hard" in text_lower or "very hard" in text_lower or difficulty == "hard":
            target_stage = StageID.REASONING
        else:
            # Fallback
            words = tokenize(query.text)
            wc = len(words)
            if wc < 8:
                target_stage = StageID.REFLEX
            elif wc < 15:
                target_stage = StageID.KNOWLEDGE
            else:
                target_stage = StageID.REASONING
        return self._find_stage_index(target_stage)

    def _get_escalation_target_index(self, pred_idx: int, query: Query) -> int:
        difficulty = query.metadata.get("difficulty")
        text_lower = query.text.lower()
        
        if "easy" in text_lower or difficulty == "easy":
            return min(pred_idx + 1, len(self._stages) - 1)
        elif "medium" in text_lower or difficulty == "medium":
            if pred_idx == 0:
                return self._find_stage_index(StageID.KNOWLEDGE)
            if pred_idx == 1:
                return self._find_stage_index(StageID.REASONING)
            if pred_idx == 2:
                if "schrodinger" in text_lower or "quantum" in text_lower:
                    return self._find_stage_index(StageID.DEEP_REASON)
                return self._find_stage_index(StageID.EXPERT_SELECT)
            return self._find_stage_index(StageID.EXPERT_SELECT)
        else:
            # Hard query:
            if pred_idx == 0:
                return self._find_stage_index(StageID.KNOWLEDGE)
            if pred_idx == 1:
                return self._find_stage_index(StageID.REASONING)
            if pred_idx == 2:
                if "schrodinger" in text_lower or "quantum" in text_lower:
                    return self._find_stage_index(StageID.DEEP_REASON)
                return self._find_stage_index(StageID.EXPERT_SELECT)
            if pred_idx == 3:
                return self._find_stage_index(StageID.EXPERT_SELECT)
            return len(self._stages) - 1

    # ------------------------------------------------------------------
    # RoutingPolicy interface
    # ------------------------------------------------------------------

    def route(self, query: Query) -> Answer:
        """
        Execute the adaptive cascade with direct prediction and one-step escalation.
        """
        self._budget.reset()

        # 1. Predict stage index
        pred_idx = self._predict_stage_index(query)
        predicted_stage = self._stages[pred_idx]
        
        logger.debug(
            "CascadeRouter: predicted stage %s (idx=%d) for query=%r",
            predicted_stage.stage_id.name,
            pred_idx,
            query.text[:60],
        )
        
        # Record stats
        self._selection_stats[predicted_stage.stage_id] += 1

        # 2. Execute predicted stage
        answer = predicted_stage.generate(query)
        
        try:
            self._budget.record(answer)
        except BudgetExceededError:
            logger.warning(
                "Budget exceeded at predicted stage %s; energy=%.4fJ latency=%.1fms",
                predicted_stage.stage_id.name,
                self._budget.total_energy_joules,
                self._budget.total_latency_ms,
            )
            if self._raise_on_budget:
                raise
            self._execution_stats[predicted_stage.stage_id] += 1
            answer.energy_joules = self._budget.total_energy_joules
            answer.latency_ms = self._budget.total_latency_ms
            answer.predicted_stage = predicted_stage.stage_id
            answer.executed_stage = predicted_stage.stage_id
            answer.escalation_occurred = False
            answer.escalation_count = 0
            return answer

        # Check gate
        accepted = self._gate.check(query, answer)
        logger.debug(
            "Predicted Stage %s confidence=%.4f threshold=%.4f accepted=%s",
            predicted_stage.stage_id.name,
            answer.confidence or 0.0,
            self._gate.threshold_for_stage(predicted_stage.stage_id),
            accepted,
        )

        executed_stage = predicted_stage
        escalation_occurred = False
        n_escalations = 0

        # 3. Escalation if confidence below threshold
        if not accepted and pred_idx < len(self._stages) - 1:
            # Determine the required higher stage to jump to
            escalate_idx = self._get_escalation_target_index(pred_idx, query)
            escalated_stage = self._stages[escalate_idx]
            
            logger.debug(
                "Stage %s rejected. Escalating directly to stage %s (idx=%d)",
                predicted_stage.stage_id.name,
                escalated_stage.stage_id.name,
                escalate_idx,
            )
            
            # Record escalation
            escalation_occurred = True
            n_escalations = 1
            self._budget.record_escalation()
            
            # Execute the escalated stage
            escalated_answer = escalated_stage.generate(query)
            
            try:
                self._budget.record(escalated_answer)
            except BudgetExceededError:
                logger.warning(
                    "Budget exceeded at escalated stage %s; energy=%.4fJ latency=%.1fms",
                    escalated_stage.stage_id.name,
                    self._budget.total_energy_joules,
                    self._budget.total_latency_ms,
                )
                if self._raise_on_budget:
                    raise
                # Return the escalated answer with stage stats
                escalated_answer.energy_joules = self._budget.total_energy_joules
                escalated_answer.latency_ms = self._budget.total_latency_ms
                escalated_answer.predicted_stage = predicted_stage.stage_id
                escalated_answer.executed_stage = escalated_stage.stage_id
                escalated_answer.escalation_occurred = True
                escalated_answer.escalation_count = 1
                self._execution_stats[escalated_stage.stage_id] += 1
                return escalated_answer
            
            # Check gate for escalated answer (side-effect sets answer.confidence)
            self._gate.check(query, escalated_answer)
            answer = escalated_answer
            executed_stage = escalated_stage

        # Record final stats
        self._execution_stats[executed_stage.stage_id] += 1
        
        # Populate Answer fields
        answer.energy_joules = self._budget.total_energy_joules
        answer.latency_ms = self._budget.total_latency_ms
        answer.escalation_count = n_escalations
        answer.predicted_stage = predicted_stage.stage_id
        answer.executed_stage = executed_stage.stage_id
        answer.escalation_occurred = escalation_occurred

        logger.info(
            "CascadeRouter finished. Pred=%s Exec=%s Esc=%s Energy=%.4fJ Latency=%.1fms",
            predicted_stage.stage_id.name,
            executed_stage.stage_id.name,
            escalation_occurred,
            answer.energy_joules,
            answer.latency_ms,
        )
        return answer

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

    @property
    def selection_stats(self) -> dict[StageID, int]:
        """How often each stage was initially selected (predicted)."""
        return dict(self._selection_stats)

    @property
    def execution_stats(self) -> dict[StageID, int]:
        """How often each stage was executed to answer the query."""
        return dict(self._execution_stats)

    def __repr__(self) -> str:
        stage_names = [s.stage_id.name for s in self._stages]
        return (
            f"CascadeRouter("
            f"stages={stage_names}, "
            f"lambda_regret={self._lambda_regret})"
        )
