"""Stage 2 reasoning tier: a small structured reasoning stub."""

from __future__ import annotations

import time

from src._shared import (
    estimate_flops_for_stage,
    estimate_resource_usage_from_flops,
    lookup_knowledge_fact,
    tokenize,
)
from src.stages.base import BaseStage
from src.types import Answer, Query, StageID


class Stage2Reasoning(BaseStage):
    """Reasoning stage that expands the prompt into a short chain of thought."""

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
        return StageID.REASONING

    def generate(self, query: Query) -> Answer:
        start = time.perf_counter()
        fact = lookup_knowledge_fact(query.text, max_rank=3)
        keywords = tokenize(query.text)
        signal = ", ".join(keywords[:5]) if keywords else "the core request"
        if fact is not None:
            answer_text = (
                f"[Reasoning] Step 1: isolate {signal}. Step 2: connect the constraints. "
                f"Step 3: conclude that {fact.answer}."
            )
        else:
            answer_text = (
                f"[Reasoning] Step 1: isolate {signal}. "
                f"Step 2: connect the constraints. Step 3: give the most direct answer to {query.text[:80]}"
            )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        flops = estimate_flops_for_stage(self.stage_id, len(keywords))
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


__all__ = ["Stage2Reasoning"]
