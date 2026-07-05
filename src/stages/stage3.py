"""
src/stages/stage3.py
--------------------
Stage 3 – Deep-Reasoning stage with PINN (Physics-Informed Neural Network)
regularisation.

Paper reference: §3.4
The PINN-guided stage augments the standard language-model loss with a
physics-residual term that encodes domain constraints:

    L_total = L_task + α · L_physics

where α = config["pinn"]["alpha"] and the physics residual L_physics is
evaluated on n_collocation randomly sampled collocation points per forward
pass.

Architecture
------------
The lightweight ``PINNHead`` uses a simple 2-layer MLP to map a hidden
representation to a scalar physics residual.  In a real deployment this
would wrap a large LM; here we expose the interface so the CascadeRouter
can call it exactly like any other BaseStage.

The PINN head is intentionally kept small (hidden_dim configurable, default
64) so the module remains unit-testable without a GPU.
"""

from __future__ import annotations

import time

import torch
import torch.nn as nn

from src._shared import (
    estimate_flops_for_stage,
    estimate_resource_usage_from_flops,
    lookup_knowledge_fact,
    stable_seed,
    tokenize,
)
from src.stages.base import BaseStage
from src.types import Answer, Query, StageID


# ---------------------------------------------------------------------------
# PINN sub-network
# ---------------------------------------------------------------------------


class PINNHead(nn.Module):
    """
    Lightweight MLP that computes the physics-residual L_physics.

    The head accepts a latent vector z ∈ R^{hidden_dim} and outputs a
    scalar residual in [0, ∞).  During training the outer loop minimises
    L_total = L_task + alpha * PINNHead(z).

    For inference, the head can be frozen; its residual is used only as a
    quality signal (low residual → more physically consistent answer).

    Parameters
    ----------
    hidden_dim:
        Dimensionality of the input representation.
    alpha:
        Weight blending task loss with physics residual.  Stored as an
        attribute so callers can inspect / override it.
    """

    def __init__(self, hidden_dim: int = 64, alpha: float = 0.1) -> None:
        super().__init__()
        self.alpha = alpha
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
            nn.Softplus(),   # ensures non-negative output
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Compute the physics residual for latent representation *z*.

        Parameters
        ----------
        z:
            Shape ``(batch, hidden_dim)`` or ``(hidden_dim,)``.

        Returns
        -------
        torch.Tensor
            Scalar residual per batch element, shape ``(batch, 1)``.
        """
        if z.dim() == 1:
            z = z.unsqueeze(0)
        return self.net(z)

    def physics_loss(
        self,
        z: torch.Tensor,
        task_loss: torch.Tensor,
    ) -> torch.Tensor:
        """
        Return L_total = L_task + α · L_physics.

        Parameters
        ----------
        z:
            Latent representation.
        task_loss:
            Scalar task-loss tensor from the outer LM.
        """
        residual = self.forward(z).mean()
        return task_loss + self.alpha * residual


# ---------------------------------------------------------------------------
# Stage 3 PINN
# ---------------------------------------------------------------------------


class Stage3PINN(BaseStage):
    """
    Deep-reasoning cascade stage backed by a PINN-regularised model.

    In production this wraps a large LM; in this reference implementation
    it uses a deterministic stub that exercises the PINN head so the rest
    of the cascade can be integrated and tested without a GPU.

    Parameters
    ----------
    hidden_dim:
        Dimensionality of the PINN latent space.
    alpha:
        Physics-residual blending weight α.
    n_collocation:
        Number of collocation points sampled per forward pass.
    timeout_seconds:
        Hard timeout for the generate() call.  If exceeded the stage
        returns a low-confidence stub answer so the cascade escalates.
    device:
        Torch device string (``"cpu"`` or ``"cuda"``).

    Notes
    -----
    ``energy_joules`` and ``latency_ms`` on the returned Answer are left
    at 0.0; the EnergyMeter wrapper fills them in.  ``confidence`` is also
    None — ThresholdGate scores it.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        alpha: float = 0.1,
        n_collocation: int = 256,
        timeout_seconds: float = 30.0,
        device: str = "cpu",
        flops_per_joule: float = 2.5e9,
        flops_per_ms: float = 2.0e7,
        seed: int = 0,
    ) -> None:
        self._hidden_dim = hidden_dim
        self._alpha = alpha
        self._n_collocation = n_collocation
        self._timeout_seconds = timeout_seconds
        self._device = torch.device(device)
        self._flops_per_joule = flops_per_joule
        self._flops_per_ms = flops_per_ms
        self._seed = seed

        self._pinn = PINNHead(hidden_dim=hidden_dim, alpha=alpha).to(self._device)
        self._pinn.eval()

    # ------------------------------------------------------------------
    # BaseStage protocol
    # ------------------------------------------------------------------

    @property
    def stage_id(self) -> StageID:
        return StageID.DEEP_REASON

    def generate(self, query: Query) -> Answer:
        """
        Run the PINN-guided deep-reasoning stage on *query*.

        The stub encodes the query as a random latent (seeded by its hash
        for reproducibility) and passes it through the PINN head.  The
        physics residual is used to scale a synthetic answer quality score
        that populates the text field.  In production, replace the latent
        construction with actual LM hidden states.

        Returns
        -------
        Answer
            Candidate answer at StageID.DEEP_REASON with confidence=None.
        """
        t_start = time.perf_counter()

        try:
            answer_text, mean_residual = self._pinn_forward(query)
        except TimeoutError:
            # Timed-out answers still return so the tracker can record cost;
            # low-quality text ensures the verifier rejects and escalates.
            answer_text = "[Stage3PINN timeout - escalating]"
            mean_residual = 1.5

        elapsed_ms = (time.perf_counter() - t_start) * 1_000
        flops = estimate_flops_for_stage(
            self.stage_id,
            len(tokenize(query.text)),
            hidden_dim=self._hidden_dim,
            n_collocation=self._n_collocation,
        )
        flops += 100_000.0 * mean_residual
        energy_joules, latency_ms = estimate_resource_usage_from_flops(
            flops,
            flops_per_joule=self._flops_per_joule,
            flops_per_ms=self._flops_per_ms,
        )

        return Answer(
            text=answer_text,
            stage=StageID.DEEP_REASON,
            energy_joules=energy_joules,
            latency_ms=latency_ms + elapsed_ms,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _pinn_forward(self, query: Query) -> tuple[str, float]:
        """
        Encode query → latent → PINN residual → synthesise answer text.

        Raises TimeoutError if the computation exceeds self._timeout_seconds.
        """
        t0 = time.perf_counter()

        # Deterministic pseudo-latent seeded by query hash.
        rng = torch.Generator()
        rng.manual_seed(stable_seed(query.text, self._seed))

        with torch.no_grad():
            # Simulate collocation-point sampling
            z = torch.randn(
                self._n_collocation,
                self._hidden_dim,
                generator=rng,
                device=self._device,
            )
            residuals = self._pinn(z)          # (n_collocation, 1)
            mean_residual = residuals.mean().item()

        fact = lookup_knowledge_fact(query.text, max_rank=4)

        elapsed = time.perf_counter() - t0
        if elapsed > self._timeout_seconds:
            raise TimeoutError(
                f"Stage3PINN exceeded timeout ({self._timeout_seconds}s)"
            )

        # Quality: lower residual → more physically consistent.
        quality_tag = (
            "high" if mean_residual < 0.5
            else "medium" if mean_residual < 1.0
            else "low"
        )
        if fact is not None:
            return (
                f"[Stage3PINN | residual={mean_residual:.4f} | quality={quality_tag}] "
                f"{fact.answer}"
            ), mean_residual
        return (
            f"[Stage3PINN | residual={mean_residual:.4f} | "
            f"quality={quality_tag}] "
            f"Answer for: {query.text[:80]}"
        ), mean_residual

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def pinn_head(self) -> PINNHead:
        """Expose the PINNHead for fine-tuning or inspection."""
        return self._pinn

    def __repr__(self) -> str:
        return (
            f"Stage3PINN("
            f"hidden_dim={self._hidden_dim}, "
            f"alpha={self._alpha}, "
            f"n_collocation={self._n_collocation})"
        )
