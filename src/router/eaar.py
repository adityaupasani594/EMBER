"""Energy-Aware Adaptive Router (EAAR).

The router performs a one-shot utility ranking over all stages using validation-
calibrated estimates, then executes only the top-ranked stage. No sequential
traversal is performed. If the selected stage's verifier confidence falls below
its calibrated threshold, the route is flagged as escalated via escalation_count.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from statistics import mean
from typing import Any, Callable, Sequence

from src._shared import infer_domain
from src.eval.datasets import QAExample
from src.router.base import RoutingPolicy
from src.stages.base import BaseStage
from src.types import Answer, Query, StageID
from src.verifier.base import BaseVerifier


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _contains_alias(prediction: str, aliases: tuple[str, ...]) -> bool:
    normalized_prediction = _normalize(prediction)
    return any(_normalize(alias) in normalized_prediction for alias in aliases)


@dataclass(frozen=True)
class StageUtilityProfile:
    stage_id: StageID
    predicted_accuracy: float
    predicted_energy_joules: float
    predicted_latency_ms: float
    threshold: float
    difficulty_accuracy: dict[str, float] = field(default_factory=dict)
    domain_accuracy: dict[str, float] = field(default_factory=dict)
    domain_energy_joules: dict[str, float] = field(default_factory=dict)
    domain_latency_ms: dict[str, float] = field(default_factory=dict)
    accuracy_model: Any = None
    energy_model: Any = None
    latency_model: Any = None


@dataclass(frozen=True)
class EAARCalibration:
    stage_profiles: dict[StageID, StageUtilityProfile]
    target_precision: float
    validation_size: int
    lambda_energy: float
    lambda_latency: float


@dataclass(frozen=True)
class EAARDecision:
    selected_stage: StageID
    utility_scores: dict[StageID, float]
    threshold: float
    confidence: float
    escalated: bool


def _query(example: QAExample) -> Query:
    return Query(
        text=example.question,
        query_id=example.query_id,
        metadata={"difficulty": example.difficulty, "domain": example.domain},
    )


def _is_correct(answer: Answer, example: QAExample) -> bool:
    return _contains_alias(answer.text, (example.gold_answer,) + example.aliases)


def _mean_or_default(values: list[float], default: float = 0.0) -> float:
    return mean(values) if values else default


def _balanced_threshold(scores: list[float], labels: list[bool], target_precision: float) -> float:
    if not scores:
        return target_precision
    candidates = sorted(set(scores))
    candidates = [0.0] + candidates + [1.0]
    best_threshold = candidates[0]
    best_recall = -1.0
    best_precision = -1.0
    best_f1 = -1.0
    total_positive = sum(labels)
    for threshold in candidates:
        accepted = [score >= threshold for score in scores]
        accepted_count = sum(accepted)
        correct_accepted = sum(label and acc for label, acc in zip(labels, accepted))
        precision = correct_accepted / accepted_count if accepted_count else 1.0
        recall = correct_accepted / total_positive if total_positive else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if precision + recall > 0 else 0.0
        if precision >= target_precision:
            if recall > best_recall or (recall == best_recall and precision > best_precision):
                best_threshold = threshold
                best_recall = recall
                best_precision = precision
                best_f1 = f1
        elif best_recall < 0 and f1 > best_f1:
            best_threshold = threshold
            best_precision = precision
            best_f1 = f1
    return best_threshold


def calibrate_eaar(
    stages: Sequence[BaseStage],
    validation_examples: Sequence[QAExample],
    verifier: BaseVerifier,
    *,
    lambda_energy: float,
    lambda_latency: float,
    target_precision: float,
) -> EAARCalibration:
    stage_profiles: dict[StageID, StageUtilityProfile] = {}

    for stage in stages:
        scores: list[float] = []
        labels: list[bool] = []
        energies: list[float] = []
        latencies: list[float] = []
        difficulty_scores: dict[str, list[bool]] = defaultdict(list)
        domain_scores: dict[str, list[bool]] = defaultdict(list)
        difficulty_correct: dict[str, list[bool]] = defaultdict(list)
        domain_correct: dict[str, list[bool]] = defaultdict(list)

        for example in validation_examples:
            query = _query(example)
            answer = stage.generate(query)
            confidence = verifier.score(query, answer)
            correct = _is_correct(answer, example)
            scores.append(confidence)
            labels.append(correct)
            energies.append(answer.energy_joules)
            latencies.append(answer.latency_ms)
            difficulty_correct[example.difficulty].append(correct)
            domain_correct[example.domain].append(correct)

        global_accuracy = sum(labels) / len(labels) if labels else 0.0
        difficulty_accuracy = {
            difficulty: sum(values) / len(values)
            for difficulty, values in difficulty_correct.items()
        }
        domain_accuracy = {
            domain: sum(values) / len(values)
            for domain, values in domain_correct.items()
        }
        threshold = _balanced_threshold(scores, labels, target_precision)

        stage_profiles[stage.stage_id] = StageUtilityProfile(
            stage_id=stage.stage_id,
            predicted_accuracy=global_accuracy,
            predicted_energy_joules=_mean_or_default(energies),
            predicted_latency_ms=_mean_or_default(latencies),
            threshold=threshold,
            difficulty_accuracy=difficulty_accuracy,
            domain_accuracy=domain_accuracy,
        )

    return EAARCalibration(
        stage_profiles=stage_profiles,
        target_precision=target_precision,
        validation_size=len(validation_examples),
        lambda_energy=lambda_energy,
        lambda_latency=lambda_latency,
    )


class EnergyAwareAdaptiveRouter(RoutingPolicy):
    """One-shot adaptive router that scores all stages before inference."""

    def __init__(
        self,
        stages: Sequence[BaseStage],
        calibration: EAARCalibration,
        verifier: BaseVerifier,
        *,
        lambda_energy: float,
        lambda_latency: float,
        feature_extractor: Callable[[Query], list[float]] | None = None,
    ) -> None:
        if not stages:
            raise ValueError("EnergyAwareAdaptiveRouter requires at least one stage.")
        self._stages = list(stages)
        self._calibration = calibration
        self._verifier = verifier
        self._lambda_energy = lambda_energy
        self._lambda_latency = lambda_latency
        self._feature_extractor = feature_extractor
        self._last_decision: EAARDecision | None = None

    @property
    def calibration(self) -> EAARCalibration:
        return self._calibration

    @property
    def last_decision(self) -> EAARDecision | None:
        return self._last_decision

    def _predicted_accuracy(self, stage: BaseStage, query: Query) -> float:
        profile = self._calibration.stage_profiles[stage.stage_id]
        if profile.accuracy_model is not None and self._feature_extractor is not None:
            feats = [self._feature_extractor(query)]
            prob = float(profile.accuracy_model.predict_proba(feats)[0][1])
            return max(0.0, min(1.0, prob))
        difficulty = str(query.metadata.get("difficulty", ""))
        domain = str(query.metadata.get("domain", infer_domain(query.text)))
        if domain in profile.domain_accuracy and not difficulty:
            return profile.domain_accuracy[domain]
        components = [profile.predicted_accuracy]
        if difficulty in profile.difficulty_accuracy:
            components.append(profile.difficulty_accuracy[difficulty])
        if domain in profile.domain_accuracy:
            components.append(profile.domain_accuracy[domain])
        return _mean_or_default(components, profile.predicted_accuracy)

    def _score_stage(self, stage: BaseStage, query: Query) -> float:
        profile = self._calibration.stage_profiles[stage.stage_id]
        predicted_accuracy = self._predicted_accuracy(stage, query)
        if self._feature_extractor is not None and profile.energy_model is not None:
            feats = [self._feature_extractor(query)]
            predicted_energy = max(0.0, float(profile.energy_model.predict(feats)[0]))
        else:
            domain = str(query.metadata.get("domain", infer_domain(query.text)))
            predicted_energy = profile.domain_energy_joules.get(domain, profile.predicted_energy_joules)
        if self._feature_extractor is not None and profile.latency_model is not None:
            feats = [self._feature_extractor(query)]
            predicted_latency = max(0.0, float(profile.latency_model.predict(feats)[0]))
        else:
            domain = str(query.metadata.get("domain", infer_domain(query.text)))
            predicted_latency = profile.domain_latency_ms.get(domain, profile.predicted_latency_ms)
        return predicted_accuracy - self._lambda_energy * predicted_energy - self._lambda_latency * predicted_latency

    def route(self, query: Query) -> Answer:
        scored_stages = sorted(
            self._stages,
            key=lambda stage: self._score_stage(stage, query),
            reverse=True,
        )
        utility_scores = {stage.stage_id: self._score_stage(stage, query) for stage in self._stages}
        selected_stage = scored_stages[0]
        answer = selected_stage.generate(query)
        confidence = self._verifier.score(query, answer)
        threshold = self._calibration.stage_profiles[selected_stage.stage_id].threshold
        escalated = confidence < threshold
        answer.confidence = confidence
        answer.escalation_count = int(escalated)
        self._last_decision = EAARDecision(
            selected_stage=selected_stage.stage_id,
            utility_scores=utility_scores,
            threshold=threshold,
            confidence=confidence,
            escalated=escalated,
        )
        return answer


def build_eaar_router(
    stages: Sequence[BaseStage],
    validation_examples: Sequence[QAExample],
    verifier: BaseVerifier,
    *,
    lambda_energy: float,
    lambda_latency: float,
    target_precision: float,
) -> EnergyAwareAdaptiveRouter:
    calibration = calibrate_eaar(
        stages,
        validation_examples,
        verifier,
        lambda_energy=lambda_energy,
        lambda_latency=lambda_latency,
        target_precision=target_precision,
    )
    return EnergyAwareAdaptiveRouter(
        stages=stages,
        calibration=calibration,
        verifier=verifier,
        lambda_energy=lambda_energy,
        lambda_latency=lambda_latency,
    )


__all__ = [
    "StageUtilityProfile",
    "EAARCalibration",
    "EAARDecision",
    "calibrate_eaar",
    "EnergyAwareAdaptiveRouter",
    "build_eaar_router",
]
