"""Rule-based verifier used by the canonical pipeline."""

from __future__ import annotations

from src._shared import answer_domain_score, clamp01, infer_domain, lexical_overlap, tokenize
from src.types import Answer, Query
from src.verifier.base import BaseVerifier


class RuleBasedVerifier(BaseVerifier):
    """Deterministic verifier that scores overlap, structure, and domain fit.

    A rule-based scorer is used here because the repository does not yet ship
    a trained judge model or an external judge service. This keeps the demo
    pipeline reproducible while still avoiding a hardcoded constant score.
    """

    def __init__(self, *, stage_bonus: float = 0.06) -> None:
        self._stage_bonus = stage_bonus

    def score(self, query: Query, answer: Answer) -> float:
        overlap = lexical_overlap(query.text, answer.text)
        domain_bonus = 0.08 if infer_domain(query.text) == infer_domain(answer.text) else 0.0
        structure_bonus = 0.04 if "[" in answer.text and "]" in answer.text else 0.0
        length_bonus = min(0.16, len(tokenize(answer.text)) / 100.0)
        stage_bonus = self._stage_bonus * int(answer.stage)
        proxy = answer_domain_score(query.text, answer.text)
        return clamp01(proxy + 0.25 * overlap + domain_bonus + structure_bonus + length_bonus + stage_bonus)


__all__ = ["RuleBasedVerifier"]
