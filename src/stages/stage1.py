"""Stage 1 knowledge tier: a cheap lookup and fact synthesis stage."""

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


class Stage1Knowledge(BaseStage):
    """Mid-tier stage that responds with a small domain-aware lookup."""

    _FACTS = {
        "physics": [
            "Conservation laws usually provide the first useful constraint.",
            "Energy balance often narrows the solution space quickly.",
        ],
        "math": [
            "A compact definition plus a worked relation is often enough.",
            "Checking the domain and boundary conditions is a good first pass.",
        ],
        "code": [
            "The simplest fix is usually to inspect inputs, outputs, and types.",
            "A small reproducible example is the fastest route to diagnosis.",
        ],
        "reasoning": [
            "Step-by-step logic is critical to check premises and deductions.",
            "Identify the logical connectors and structural elements first.",
        ],
        "retrieval": [
            "A direct lookup with source grounding is the safest answer path.",
            "Answer with the most relevant fact and keep the provenance explicit.",
        ],
        "general": [
            "A concise fact plus the main caveat is usually the right level.",
            "Start with the most likely interpretation before expanding further.",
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
        return StageID.KNOWLEDGE

    def generate(self, query: Query) -> Answer:
        start = time.perf_counter()
        fact = lookup_knowledge_fact(query.text, max_rank=2)
        domain = infer_domain(query.text)
        keywords = tokenize(query.text)[:4]
        anchor = ", ".join(keywords) if keywords else "the request"
        if fact is not None:
            answer_text = (
                f"[Knowledge:{domain}] {fact.answer}. "
                f"Key terms: {anchor}. Query: {query.text[:80]}"
            )
        else:
            fallback = stable_pick(self._FACTS[domain], query.text)
            answer_text = (
                f"[Knowledge:{domain}] {fallback} "
                f"Key terms: {anchor}. Query: {query.text[:80]}"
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


__all__ = ["Stage1Knowledge"]
