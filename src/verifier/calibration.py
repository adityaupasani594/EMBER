"""Calibration corpus for the learned verifier."""

from __future__ import annotations

from dataclasses import dataclass

from src.types import Answer, Query, StageID


@dataclass(frozen=True)
class CalibrationExample:
    query: Query
    answer: Answer


def default_calibration_examples() -> list[CalibrationExample]:
    return [
        CalibrationExample(
            query=Query(text="What is entropy in physics?", metadata={"difficulty": "mixed"}),
            answer=Answer(
                text="[Physics] Entropy measures the spread of energy and the number of microstates.",
                stage=StageID.DEEP_REASON,
            ),
        ),
        CalibrationExample(
            query=Query(text="Explain 2+2 and show a short derivation.", metadata={"difficulty": "easy"}),
            answer=Answer(
                text="[Math] 2 + 2 = 4 because combining two pairs gives four total items.",
                stage=StageID.REASONING,
            ),
        ),
        CalibrationExample(
            query=Query(text="Why is my Python function failing?", metadata={"difficulty": "mixed"}),
            answer=Answer(
                text="[Code] Inspect the input types, the stack trace, and the function contract.",
                stage=StageID.KNOWLEDGE,
            ),
        ),
        CalibrationExample(
            query=Query(text="Name the capital of France.", metadata={"difficulty": "easy"}),
            answer=Answer(
                text="[General] The capital of France is Paris.",
                stage=StageID.REFLEX,
            ),
        ),
        CalibrationExample(
            query=Query(text="Find the best fact-backed response for a retrieval question.", metadata={"difficulty": "mixed"}),
            answer=Answer(
                text="[Retrieval] Use the most relevant fact and state the source or evidence clearly.",
                stage=StageID.EXPERT_SELECT,
            ),
        ),
        CalibrationExample(
            query=Query(text="Show how heat relates to energy transfer.", metadata={"difficulty": "mixed"}),
            answer=Answer(
                text="[Physics] Heat transfers energy from a hotter object to a cooler one.",
                stage=StageID.KNOWLEDGE,
            ),
        ),
    ]
