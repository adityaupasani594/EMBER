"""
src/types.py
------------
Shared data-transfer objects for the EMBER / VGBR framework.

All modules import from here; nothing in types.py imports from the rest of
the package, so this file is the only safe place to declare cross-cutting
types without creating circular dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional


# ---------------------------------------------------------------------------
# Stage identifier
# ---------------------------------------------------------------------------


class StageID(IntEnum):
    """
    Ordinal tier labels used throughout the cascade.

    Lower index ⟺ cheaper, faster, less capable.
    The CascadeRouter always starts at REFLEX and escalates upwards.
    """

    REFLEX = 0           # §3.1 – 1-shot / rule-based reflex
    KNOWLEDGE = 1        # §3.2 – retrieval-augmented small LM
    REASONING = 2        # §3.3 – chain-of-thought medium LM
    DEEP_REASON = 3      # §3.4 – PINN-guided large LM
    EXPERT_SELECT = 4    # §3.5 – mixture-of-experts top tier


# ---------------------------------------------------------------------------
# Core DTOs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Query:
    """
    An immutable input request flowing through the cascade.

    Attributes
    ----------
    text:
        Raw natural-language query string.
    query_id:
        Optional opaque identifier (e.g. UUID or dataset row index).
        Useful for logging / evaluation; not used by routing logic.
    metadata:
        Arbitrary key-value bag for domain-specific annotations
        (e.g. domain tag, difficulty estimate, source dataset).
    """

    text: str
    query_id: Optional[str] = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("Query.text must not be empty or whitespace-only.")


@dataclass
class Answer:
    """
    A candidate (or final) response produced by a cascade stage.

    Attributes
    ----------
    text:
        The generated answer string.
    stage:
        Which cascade tier produced this answer.
    confidence:
        Verifier score v_s(q, ỹ_s) ∈ [0, 1].  ``None`` until the
        ThresholdGate has scored the (query, answer) pair.
    energy_joules:
        Hardware energy consumed to generate this answer (Joules).
        Filled in by the EnergyMeter wrapper around each stage.
    latency_ms:
        Wall-clock time taken to generate this answer (milliseconds).
        Filled in by the EnergyMeter wrapper around each stage.
    escalation_count:
        Number of lower-tier attempts that were rejected before this
        answer was accepted.  Used to compute the regret penalty R_π.
    """

    text: str
    stage: StageID
    confidence: Optional[float] = None
    energy_joules: float = 0.0
    latency_ms: float = 0.0
    escalation_count: int = 0
    predicted_stage: Optional[StageID] = None
    executed_stage: Optional[StageID] = None
    escalation_occurred: bool = False

    def __post_init__(self) -> None:
        if self.confidence is not None and not (0.0 <= self.confidence <= 1.0):
            raise ValueError(
                f"Answer.confidence must be in [0, 1], got {self.confidence!r}."
            )
        if self.energy_joules < 0:
            raise ValueError("Answer.energy_joules must be non-negative.")
        if self.latency_ms < 0:
            raise ValueError("Answer.latency_ms must be non-negative.")
        if self.escalation_count < 0:
            raise ValueError("Answer.escalation_count must be non-negative.")
