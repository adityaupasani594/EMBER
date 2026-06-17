"""
src/budget.py
-------------
Stateful budget tracker for the EMBER / VGBR cascade router.

The BudgetTracker accumulates the *per-query* resource costs defined in
the paper's constrained-optimisation formulation (§2.2):

    max_π  E[ U(q, ŷ_π(q)) ]
    s.t.   E[C_π(q)] ≤ B_E
           E[L_π(q)] ≤ B_L

where:
    C_π(q)  – total energy consumed to answer query q under policy π  (Joules)
    L_π(q)  – total wall-clock latency to answer query q              (ms)
    B_E     – hard energy ceiling                                      (Joules)
    B_L     – hard latency ceiling                                     (ms)

Usage
-----
    tracker = BudgetTracker(energy_budget_joules=0.5, latency_budget_ms=2000.0)

    for stage_answer in cascade:
        tracker.record(stage_answer)
        if tracker.energy_exceeded or tracker.latency_exceeded:
            raise BudgetExceededError(tracker)

    print(tracker.summary())
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from src.types import Answer


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class BudgetExceededError(Exception):
    """
    Raised when accumulated costs breach one or both hard budget ceilings.

    Attributes
    ----------
    tracker:
        The BudgetTracker instance at the moment of violation so callers
        can inspect exactly which budget was exceeded and by how much.
    """

    def __init__(self, tracker: "BudgetTracker") -> None:
        self.tracker = tracker
        over_energy = tracker.energy_exceeded
        over_latency = tracker.latency_exceeded

        parts: list[str] = []
        if over_energy:
            parts.append(
                f"energy {tracker.total_energy_joules:.4f}J "
                f"> budget {tracker.energy_budget_joules:.4f}J"
            )
        if over_latency:
            parts.append(
                f"latency {tracker.total_latency_ms:.1f}ms "
                f"> budget {tracker.latency_budget_ms:.1f}ms"
            )

        super().__init__("Budget exceeded: " + "; ".join(parts))


# ---------------------------------------------------------------------------
# Per-stage snapshot
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StageRecord:
    """Immutable record of the costs incurred at one cascade stage."""

    stage_id: int           # StageID value (int to stay import-cycle-free)
    energy_joules: float    # Energy consumed at this stage
    latency_ms: float       # Latency incurred at this stage
    confidence: Optional[float]  # Verifier score (None if not yet scored)


# ---------------------------------------------------------------------------
# BudgetTracker
# ---------------------------------------------------------------------------


@dataclass
class BudgetTracker:
    """
    Stateful accumulator for energy C_π(q) and latency L_π(q).

    Parameters
    ----------
    energy_budget_joules:
        Hard ceiling B_E.  ``None`` means unlimited.
    latency_budget_ms:
        Hard ceiling B_L.  ``None`` means unlimited.

    Attributes
    ----------
    total_energy_joules:
        Σ energy_joules over all recorded stages.
    total_latency_ms:
        Σ latency_ms over all recorded stages.
    records:
        Ordered list of StageRecord snapshots, one per recorded Answer.
    n_escalations:
        Number of times a stage answer was *rejected* (confidence < τ_s),
        driving the cascade to escalate.  Tracked externally by the router
        via ``record_escalation()``.
    """

    energy_budget_joules: Optional[float] = None
    latency_budget_ms: Optional[float] = None

    # --- internal accumulation state (not constructor args) ---
    total_energy_joules: float = field(default=0.0, init=False)
    total_latency_ms: float = field(default=0.0, init=False)
    n_escalations: int = field(default=0, init=False)
    records: list[StageRecord] = field(default_factory=list, init=False)

    # ------------------------------------------------------------------
    # Primary API
    # ------------------------------------------------------------------

    def record(self, answer: Answer) -> None:
        """
        Accumulate the energy and latency costs of *answer*.

        This should be called once per stage attempt, regardless of whether
        the answer was accepted or rejected by the verifier.

        Parameters
        ----------
        answer:
            The Answer returned by a cascade stage (with energy_joules and
            latency_ms filled in by the EnergyMeter wrapper).

        Raises
        ------
        BudgetExceededError
            If recording *answer* pushes either accumulated total beyond its
            hard ceiling.  The accumulator is updated *before* raising, so
            the tracker's state reflects the over-budget situation.
        """
        self.total_energy_joules += answer.energy_joules
        self.total_latency_ms += answer.latency_ms

        self.records.append(
            StageRecord(
                stage_id=int(answer.stage),
                energy_joules=answer.energy_joules,
                latency_ms=answer.latency_ms,
                confidence=answer.confidence,
            )
        )

        if self.energy_exceeded or self.latency_exceeded:
            raise BudgetExceededError(self)

    def record_escalation(self) -> None:
        """
        Increment the escalation counter by one.

        The CascadeRouter calls this each time a stage answer is rejected
        and routing proceeds to the next tier.  Used to compute the
        escalation-regret penalty R_π(q) = λ_R · n_escalations.
        """
        self.n_escalations += 1

    def reset(self) -> None:
        """
        Clear all accumulated state.

        Useful when reusing the same tracker object across multiple queries
        (e.g., in streaming / online inference loops).
        """
        self.total_energy_joules = 0.0
        self.total_latency_ms = 0.0
        self.n_escalations = 0
        self.records.clear()

    # ------------------------------------------------------------------
    # Budget guard predicates
    # ------------------------------------------------------------------

    @property
    def energy_exceeded(self) -> bool:
        """True iff the accumulated energy exceeds B_E."""
        if self.energy_budget_joules is None:
            return False
        return self.total_energy_joules > self.energy_budget_joules

    @property
    def latency_exceeded(self) -> bool:
        """True iff the accumulated latency exceeds B_L."""
        if self.latency_budget_ms is None:
            return False
        return self.total_latency_ms > self.latency_budget_ms

    @property
    def budget_ok(self) -> bool:
        """True iff *neither* budget ceiling has been exceeded."""
        return not self.energy_exceeded and not self.latency_exceeded

    # ------------------------------------------------------------------
    # Remaining headroom
    # ------------------------------------------------------------------

    @property
    def remaining_energy_joules(self) -> Optional[float]:
        """Joules remaining before hitting B_E; None if unconstrained."""
        if self.energy_budget_joules is None:
            return None
        return max(0.0, self.energy_budget_joules - self.total_energy_joules)

    @property
    def remaining_latency_ms(self) -> Optional[float]:
        """Milliseconds remaining before hitting B_L; None if unconstrained."""
        if self.latency_budget_ms is None:
            return None
        return max(0.0, self.latency_budget_ms - self.total_latency_ms)

    # ------------------------------------------------------------------
    # Utilisation fractions (for logging / metrics)
    # ------------------------------------------------------------------

    @property
    def energy_utilisation(self) -> Optional[float]:
        """Fraction of B_E consumed so far ∈ [0, ∞); None if unconstrained."""
        if self.energy_budget_joules is None or self.energy_budget_joules == 0:
            return None
        return self.total_energy_joules / self.energy_budget_joules

    @property
    def latency_utilisation(self) -> Optional[float]:
        """Fraction of B_L consumed so far ∈ [0, ∞); None if unconstrained."""
        if self.latency_budget_ms is None or self.latency_budget_ms == 0:
            return None
        return self.total_latency_ms / self.latency_budget_ms

    # ------------------------------------------------------------------
    # Summary / display
    # ------------------------------------------------------------------

    def summary(self) -> dict:
        """
        Return a plain-dict snapshot of the current tracking state.

        Intended for structured logging (e.g., JSON lines) and unit tests.
        """
        return {
            "total_energy_joules": self.total_energy_joules,
            "total_latency_ms": self.total_latency_ms,
            "n_escalations": self.n_escalations,
            "n_stages_attempted": len(self.records),
            "energy_budget_joules": self.energy_budget_joules,
            "latency_budget_ms": self.latency_budget_ms,
            "energy_utilisation": self.energy_utilisation,
            "latency_utilisation": self.latency_utilisation,
            "budget_ok": self.budget_ok,
        }

    def __repr__(self) -> str:
        return (
            f"BudgetTracker("
            f"energy={self.total_energy_joules:.4f}J/"
            f"{self.energy_budget_joules}J, "
            f"latency={self.total_latency_ms:.1f}ms/"
            f"{self.latency_budget_ms}ms, "
            f"escalations={self.n_escalations})"
        )
