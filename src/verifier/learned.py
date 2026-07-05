"""Learned verifier calibrated against the rule-based teacher."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src._shared import answer_domain_score, clamp01, infer_domain, lexical_overlap, tokenize
from src.types import Answer, Query
from src.verifier.base import BaseVerifier
from src.verifier.calibration import CalibrationExample, default_calibration_examples
from src.verifier.rule_based import RuleBasedVerifier


def _feature_vector(query: Query, answer: Answer) -> np.ndarray:
    query_tokens = tokenize(query.text)
    answer_tokens = tokenize(answer.text)
    query_len = len(query_tokens)
    answer_len = len(answer_tokens)
    overlap = lexical_overlap(query.text, answer.text)
    domain_match = 1.0 if infer_domain(query.text) == infer_domain(answer.text) else 0.0
    structure = 1.0 if "[" in answer.text and "]" in answer.text else 0.0
    stage_norm = int(answer.stage) / 4.0
    length_balance = 1.0 - min(1.0, abs(query_len - answer_len) / max(1, query_len + answer_len))
    teacher_proxy = answer_domain_score(query.text, answer.text)
    return np.array(
        [
            1.0,
            overlap,
            domain_match,
            structure,
            stage_norm,
            length_balance,
            teacher_proxy,
        ],
        dtype=float,
    )


@dataclass(frozen=True)
class CalibrationSummary:
    n_examples: int
    mean_teacher_score: float
    mean_learned_score: float
    rmse: float


class LearnedVerifier(BaseVerifier):
    """Small calibrated scorer trained from rule-based teacher labels.

    A learned scorer is used in the canonical pipeline because the repository
    does not yet include a trainable judge model or an external LLM-as-judge
    integration. We fit a linear calibrator against scores emitted by the
    deterministic rule-based verifier so the runtime path is not a hardcoded
    constant while remaining reproducible and testable.
    """

    def __init__(self, weights: np.ndarray, summary: CalibrationSummary) -> None:
        self._weights = weights
        self._summary = summary

    @classmethod
    def from_teacher(
        cls,
        teacher: BaseVerifier | None = None,
        calibration_examples: list[CalibrationExample] | None = None,
        ridge: float = 0.05,
    ) -> "LearnedVerifier":
        teacher = teacher or RuleBasedVerifier()
        examples = calibration_examples or default_calibration_examples()
        features = np.vstack([_feature_vector(example.query, example.answer) for example in examples])
        targets = np.array([teacher.score(example.query, example.answer) for example in examples], dtype=float)
        gram = features.T @ features
        weights = np.linalg.solve(gram + ridge * np.eye(gram.shape[0]), features.T @ targets)
        predictions = np.clip(features @ weights, 0.0, 1.0)
        rmse = float(np.sqrt(np.mean((predictions - targets) ** 2)))
        summary = CalibrationSummary(
            n_examples=len(examples),
            mean_teacher_score=float(np.mean(targets)),
            mean_learned_score=float(np.mean(predictions)),
            rmse=rmse,
        )
        return cls(weights=weights, summary=summary)

    def score(self, query: Query, answer: Answer) -> float:
        features = _feature_vector(query, answer)
        raw = float(features @ self._weights)
        return clamp01(raw)

    @property
    def calibration_summary(self) -> CalibrationSummary:
        return self._summary


__all__ = ["LearnedVerifier", "CalibrationSummary"]
