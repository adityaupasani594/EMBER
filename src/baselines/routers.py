"""Baseline routers that are drop-in swappable with the cascade router."""

from __future__ import annotations

import random
from typing import Mapping, Sequence

from src._shared import quality_proxy
from src.router.base import RoutingPolicy
from src.stages.base import BaseStage
from src.stages.stage0 import Stage0Reflex
from src.stages.stage1 import Stage1Knowledge
from src.stages.stage2 import Stage2Reasoning
from src.stages.stage3 import Stage3PINN
from src.experts.stage4 import Stage4ExpertSelection
from src.types import Answer, Query, StageID


def _default_stages() -> list[BaseStage]:
    return [
        Stage0Reflex(),
        Stage1Knowledge(),
        Stage2Reasoning(),
        Stage3PINN(),
        Stage4ExpertSelection(),
    ]


class AlwaysLargestModelRouter(RoutingPolicy):
    """Always route to the largest / last stage in the cascade."""

    def __init__(self, stages: Sequence[BaseStage] | None = None) -> None:
        self._stages = list(stages) if stages is not None else _default_stages()
        if not self._stages:
            raise ValueError("AlwaysLargestModelRouter requires at least one stage.")

    def route(self, query: Query) -> Answer:
        stage = self._stages[-1]
        answer = stage.generate(query)
        if answer.confidence is None:
            answer.confidence = quality_proxy(stage.stage_id, answer.text)
        return answer

    def __repr__(self) -> str:
        return f"AlwaysLargestModelRouter(stages={len(self._stages)})"


class RandomStageRouter(RoutingPolicy):
    """Choose a stage uniformly at random and return its answer."""

    def __init__(self, stages: Sequence[BaseStage] | None = None, seed: int | None = None) -> None:
        self._stages = list(stages) if stages is not None else _default_stages()
        if not self._stages:
            raise ValueError("RandomStageRouter requires at least one stage.")
        self._rng = random.Random(seed)

    def route(self, query: Query) -> Answer:
        stage = self._rng.choice(self._stages)
        answer = stage.generate(query)
        if answer.confidence is None:
            answer.confidence = quality_proxy(stage.stage_id, answer.text)
        return answer

    def __repr__(self) -> str:
        return f"RandomStageRouter(stages={len(self._stages)})"


class FixedThresholdRouter(RoutingPolicy):
    """Naive early-exit router that uses a fixed internal threshold table."""

    def __init__(
        self,
        stages: Sequence[BaseStage] | None = None,
        thresholds: Mapping[int, float] | None = None,
        default_threshold: float = 0.60,
    ) -> None:
        self._stages = list(stages) if stages is not None else _default_stages()
        if not self._stages:
            raise ValueError("FixedThresholdRouter requires at least one stage.")
        self._thresholds = dict(thresholds or {})
        self._default_threshold = default_threshold

    def _threshold_for(self, stage_id: StageID) -> float:
        return self._thresholds.get(int(stage_id), self._default_threshold)

    def route(self, query: Query) -> Answer:
        last_answer: Answer | None = None
        for stage in self._stages:
            answer = stage.generate(query)
            score = quality_proxy(stage.stage_id, answer.text)
            answer.confidence = score
            last_answer = answer
            if score >= self._threshold_for(stage.stage_id):
                return answer
        assert last_answer is not None
        return last_answer

    def __repr__(self) -> str:
        return f"FixedThresholdRouter(stages={len(self._stages)}, default={self._default_threshold})"


__all__ = [
    "AlwaysLargestModelRouter",
    "RandomStageRouter",
    "FixedThresholdRouter",
]
