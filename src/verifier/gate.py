"""
src/verifier/gate.py
--------------------
ThresholdGate: the concrete routing selector that stops the cascade when a
stage's verifier score meets or exceeds the configured per-stage threshold τ_s.

Paper reference: §3
    s*(q) = min { s ∈ {0,…,S} : v_s(q, ỹ_s) ≥ τ_s }

The ThresholdGate is the only component that *decides* whether to accept or
reject an answer.  It delegates confidence computation to an injected
BaseVerifier, compares the result against the YAML-configured threshold, and
mutates the Answer.confidence field in place before returning its verdict.

Design
------
- The gate is stage-aware: it reads the threshold for whichever stage produced
  the answer, so a single gate object can be used for the entire cascade.
- The thresholds dict is the ``thresholds`` section from configs/default.yaml,
  e.g. {"tau_0": 0.90, "tau_1": 0.85, …}.
- Injecting the verifier (rather than hard-coding it) allows hot-swapping
  between a fine-tuned cross-encoder, a rule-based scorer, or a stub in tests.
"""

from __future__ import annotations

from typing import Optional

from src.types import Answer, Query, StageID
from src.verifier.base import BaseVerifier


# ---------------------------------------------------------------------------
# ThresholdGate
# ---------------------------------------------------------------------------


class ThresholdGate:
    """
    Routing selector that uses per-stage confidence thresholds τ_s.

    Parameters
    ----------
    verifier:
        Concrete BaseVerifier used to score (query, answer) pairs.
    thresholds:
        Mapping from threshold key (e.g. ``"tau_0"``) to float value in
        [0, 1].  Typically loaded directly from the ``thresholds:`` section
        of configs/default.yaml.
    default_threshold:
        Fallback τ used when no key matches the stage.  Defaults to 1.0
        (never accept) to fail loudly if the config is misconfigured.

    Example
    -------
    >>> gate = ThresholdGate(verifier=MyVerifier(), thresholds=cfg["thresholds"])
    >>> accepted = gate.check(query, answer)   # True → stop; False → escalate
    """

    #: Key template for looking up the per-stage threshold.
    _KEY_TEMPLATE = "tau_{stage}"

    def __init__(
        self,
        verifier: BaseVerifier,
        thresholds: dict[str, float],
        default_threshold: float = 1.0,
    ) -> None:
        self._verifier = verifier
        self._thresholds = thresholds
        self._default = default_threshold

        # Validate at construction time so misconfigured thresholds surface
        # early rather than silently during inference.
        for key, val in thresholds.items():
            if not (0.0 <= val <= 1.0):
                raise ValueError(
                    f"Threshold '{key}' = {val!r} is outside [0, 1]."
                )

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def check(self, query: Query, answer: Answer) -> bool:
        """
        Score *answer* and decide whether to accept or escalate.

        Side-effect: sets ``answer.confidence`` to the computed score so
        downstream components (BudgetTracker, router) can log it without
        re-scoring.

        Parameters
        ----------
        query:
            The original request.  Passed unchanged to the verifier.
        answer:
            The candidate answer produced by the current stage.  Its
            ``confidence`` field is updated in place.

        Returns
        -------
        bool
            ``True``  – score ≥ τ_s → accept the answer, halt cascade.
            ``False`` – score < τ_s → reject, continue to next stage.
        """
        score = self._verifier.score(query, answer)

        # Clamp to [0, 1] to guard against misbehaving verifier impls.
        score = max(0.0, min(1.0, score))

        # Write back into the Answer so callers don't have to re-score.
        answer.confidence = score

        threshold = self._threshold_for(answer.stage)
        return score >= threshold

    # ------------------------------------------------------------------
    # Threshold lookup helpers
    # ------------------------------------------------------------------

    def threshold_for_stage(self, stage: StageID) -> float:
        """
        Return the configured threshold τ_s for *stage*.

        Falls back to ``default_threshold`` if the key is absent from the
        config dict (e.g. when running with a partial config during tests).
        """
        return self._threshold_for(stage)

    def _threshold_for(self, stage: StageID) -> float:
        key = self._KEY_TEMPLATE.format(stage=int(stage))
        return self._thresholds.get(key, self._default)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def verifier(self) -> BaseVerifier:
        """The underlying verifier instance."""
        return self._verifier

    @property
    def thresholds(self) -> dict[str, float]:
        """A copy of the configured threshold mapping."""
        return dict(self._thresholds)

    def __repr__(self) -> str:
        return (
            f"ThresholdGate("
            f"verifier={self._verifier!r}, "
            f"thresholds={self._thresholds!r})"
        )


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------


def make_threshold_gate(
    verifier: BaseVerifier,
    config: dict,
    *,
    default_threshold: float = 1.0,
) -> ThresholdGate:
    """
    Construct a ThresholdGate from the top-level YAML config dict.

    Parameters
    ----------
    verifier:
        Concrete verifier to inject.
    config:
        Full config dict (e.g. loaded via ``yaml.safe_load``).
        Must contain a ``"thresholds"`` key.
    default_threshold:
        Fallback used for stages absent from ``config["thresholds"]``.

    Example
    -------
    >>> import yaml
    >>> with open("configs/default.yaml") as f:
    ...     cfg = yaml.safe_load(f)
    >>> gate = make_threshold_gate(my_verifier, cfg)
    """
    thresholds: dict[str, float] = config.get("thresholds", {})
    return ThresholdGate(
        verifier=verifier,
        thresholds=thresholds,
        default_threshold=default_threshold,
    )
