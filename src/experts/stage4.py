"""Stage 4 expert-selection tier: a final high-capability router target."""

from __future__ import annotations

import time

from src._shared import (
    estimate_flops_for_stage,
    estimate_resource_usage_from_flops,
    infer_domain,
    lookup_knowledge_fact,
    stable_pick,
    tokenize,
)
from src.stages.base import BaseStage
from src.types import Answer, Query, StageID


class Stage4ExpertSelection(BaseStage):
    """Top-tier stage that picks a domain-specialist expert path."""

    _EXPERTS = {
        "physics": [
            "physics-specialist ensemble",
            "symbolic-and-simulation physics expert",
        ],
        "math": [
            "algebraic proof expert",
            "symbolic reasoning expert",
        ],
        "code": [
            "systems debugging expert",
            "code synthesis expert",
        ],
        "reasoning": [
            "formal deduction expert",
            "logical proof and inference expert",
        ],
        "retrieval": [
            "retrieval-grounding expert",
            "fact-assembly expert",
        ],
        "general": [
            "generalist expert ensemble",
            "broad-knowledge expert",
        ],
    }

    def __init__(
        self,
        *,
        flops_per_joule: float = 2.5e9,
        flops_per_ms: float = 2.0e7,
    ) -> None:
        self._flops_per_joule = flops_per_joule
        self._flops_per_ms = flops_per_ms

    @property
    def stage_id(self) -> StageID:
        return StageID.EXPERT_SELECT

    def generate(self, query: Query) -> Answer:
        start = time.perf_counter()
        fact = lookup_knowledge_fact(query.text, max_rank=5)
        domain = infer_domain(query.text)
        expert = stable_pick(self._EXPERTS[domain], query.text)
        keywords = tokenize(query.text)[:5]
        focus = ", ".join(keywords) if keywords else "the request"
        if fact is not None:
            answer_text = (
                f"[ExpertSelect:{domain}] Selected {expert} for {focus}. "
                f"Final synthesis: {fact.answer}."
            )
        else:
            answer_text = (
                f"[ExpertSelect:{domain}] Selected {expert} for {focus}. "
                f"Final synthesis: {query.text[:120]}"
            )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        flops = estimate_flops_for_stage(self.stage_id, len(tokenize(query.text)))
        energy_joules, latency_ms = estimate_resource_usage_from_flops(
            flops,
            flops_per_joule=self._flops_per_joule,
            flops_per_ms=self._flops_per_ms,
        )
        return Answer(
            text=answer_text,
            stage=self.stage_id,
            energy_joules=energy_joules,
            latency_ms=latency_ms + elapsed_ms,
        )


__all__ = ["Stage4ExpertSelection"]
