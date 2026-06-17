"""
src/qubo/solver.py
------------------
QUBOSolver: wraps the open-source simulated-annealing sampler from
``dwave-neal`` (via the ``dimod`` API) to solve the stage-selection
combinatorial optimisation problem.

Paper reference: §4
The stage-selection QUBO encodes the binary choice of which stages to
activate as:

    minimise  x^T Q x,   x ∈ {0, 1}^n

where:
  - x_s = 1 means stage s is activated in the routing plan.
  - Q ∈ R^{n×n} is the QUBO matrix whose diagonal captures per-stage costs
    and whose off-diagonal entries capture interaction penalties (e.g., running
    both a cheap and an expensive stage simultaneously).

Usage
-----
    from src.qubo.solver import QUBOSolver, build_stage_qubo

    Q = build_stage_qubo(energy_costs, latency_costs, lambda_energy, lambda_latency)
    solver = QUBOSolver.from_config(config["qubo"])
    result = solver.solve(Q)
    print(result.best_sample)    # {0: 0, 1: 1, 2: 0, …}
    print(result.best_energy)    # objective value of best sample
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import dimod
import neal

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class QUBOResult:
    """
    Return type of QUBOSolver.solve().

    Attributes
    ----------
    best_sample:
        Best (lowest-energy) binary variable assignment as
        ``{variable_index: 0_or_1}``.
    best_energy:
        Objective value x^T Q x for best_sample.
    all_samples:
        All ``num_reads`` samples returned by the SA sampler, ordered by
        energy (lowest first).
    sample_energies:
        Objective values corresponding to each entry in all_samples.
    num_occurrences:
        How many times each sample was returned (degenerate SA reads).
    solver_info:
        Timing and sampler metadata from the dimod SampleSet.
    """

    best_sample: dict[int, int]
    best_energy: float
    all_samples: list[dict[int, int]] = field(default_factory=list)
    sample_energies: list[float] = field(default_factory=list)
    num_occurrences: list[int] = field(default_factory=list)
    solver_info: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# QUBOSolver
# ---------------------------------------------------------------------------


class QUBOSolver:
    """
    Simulated-annealing QUBO solver backed by ``dwave-neal``.

    The solver wraps ``neal.SimulatedAnnealingSampler`` through the
    ``dimod`` BinaryQuadraticModel (BQM) interface, providing a clean
    API that hides SA hyper-parameters and returns a typed result.

    Parameters
    ----------
    num_sweeps:
        Number of SA sweeps per read.  More sweeps → better solution
        quality at the cost of higher wall-clock time.
    num_reads:
        Number of independent SA reads.  Best sample is taken over all
        reads.
    beta_schedule_type:
        Temperature schedule type: ``"geometric"`` or ``"linear"``.
    beta_range:
        ``(beta_min, beta_max)`` — initial (hot) and final (cold)
        inverse temperatures.
    seed:
        Random seed for the SA sampler (``None`` = non-deterministic).

    Example
    -------
    >>> solver = QUBOSolver(num_sweeps=1000, num_reads=10, seed=42)
    >>> Q = {(0, 0): -1.0, (1, 1): -1.0, (0, 1): 2.0}   # 2-var example
    >>> result = solver.solve(Q)
    >>> result.best_sample
    {0: 1, 1: 0}   # or {0: 0, 1: 1}
    """

    def __init__(
        self,
        num_sweeps: int = 1000,
        num_reads: int = 10,
        beta_schedule_type: str = "geometric",
        beta_range: tuple[float, float] = (0.1, 4.0),
        seed: Optional[int] = 42,
    ) -> None:
        self._num_sweeps = num_sweeps
        self._num_reads = num_reads
        self._beta_schedule_type = beta_schedule_type
        self._beta_range = beta_range
        self._seed = seed
        self._sampler = neal.SimulatedAnnealingSampler()

    # ------------------------------------------------------------------
    # Primary API
    # ------------------------------------------------------------------

    def solve(self, Q: dict[tuple[int, int], float]) -> QUBOResult:
        """
        Solve ``minimise x^T Q x`` using simulated annealing.

        Parameters
        ----------
        Q:
            QUBO matrix in upper-triangular sparse dict form.
            Keys are ``(i, j)`` pairs with i ≤ j (diagonal: i == j).
            Values are the real-valued coefficients.
            Example: ``{(0, 0): -1.5, (1, 1): -0.5, (0, 1): 2.0}``

        Returns
        -------
        QUBOResult
            Typed result container with best sample, energy, and all reads.

        Raises
        ------
        ValueError
            If Q is empty or contains no variables.
        """
        if not Q:
            raise ValueError("QUBO matrix Q must not be empty.")

        bqm = dimod.BinaryQuadraticModel.from_qubo(Q)

        logger.debug(
            "QUBOSolver.solve: n_vars=%d, num_sweeps=%d, num_reads=%d",
            bqm.num_variables,
            self._num_sweeps,
            self._num_reads,
        )

        sample_set = self._sampler.sample(
            bqm,
            num_sweeps=self._num_sweeps,
            num_reads=self._num_reads,
            beta_schedule_type=self._beta_schedule_type,
            beta_range=self._beta_range,
            seed=self._seed,
        )

        # Sort by energy (lowest first)
        sample_set = sample_set.truncate(self._num_reads)

        samples = [dict(s) for s in sample_set.samples()]
        energies = list(sample_set.data_vectors["energy"])
        occurrences = list(sample_set.data_vectors.get("num_occurrences", [1] * len(samples)))

        # Collect timing / info from dimod
        info: dict = {}
        if hasattr(sample_set, "info"):
            info = dict(sample_set.info)

        logger.debug(
            "QUBOSolver: best energy=%.6f  sample=%s",
            energies[0],
            samples[0],
        )

        return QUBOResult(
            best_sample=samples[0],
            best_energy=float(energies[0]),
            all_samples=samples,
            sample_energies=[float(e) for e in energies],
            num_occurrences=[int(o) for o in occurrences],
            solver_info=info,
        )

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, qubo_config: dict) -> "QUBOSolver":
        """
        Construct a QUBOSolver from the ``qubo:`` section of default.yaml.

        Parameters
        ----------
        qubo_config:
            Dict corresponding to ``config["qubo"]``.  Expected keys:
            ``num_sweeps``, ``num_reads``, ``beta_schedule_type``,
            ``beta_range_min``, ``beta_range_max``, ``seed``.

        Example
        -------
        >>> import yaml
        >>> with open("configs/default.yaml") as f:
        ...     cfg = yaml.safe_load(f)
        >>> solver = QUBOSolver.from_config(cfg["qubo"])
        """
        seed = qubo_config.get("seed", None)
        return cls(
            num_sweeps=int(qubo_config.get("num_sweeps", 1000)),
            num_reads=int(qubo_config.get("num_reads", 10)),
            beta_schedule_type=str(qubo_config.get("beta_schedule_type", "geometric")),
            beta_range=(
                float(qubo_config.get("beta_range_min", 0.1)),
                float(qubo_config.get("beta_range_max", 4.0)),
            ),
            seed=int(seed) if seed is not None else None,
        )

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"QUBOSolver("
            f"num_sweeps={self._num_sweeps}, "
            f"num_reads={self._num_reads}, "
            f"beta_schedule={self._beta_schedule_type}, "
            f"seed={self._seed})"
        )


# ---------------------------------------------------------------------------
# QUBO builder helpers
# ---------------------------------------------------------------------------


def build_stage_qubo(
    energy_costs: list[float],
    latency_costs: list[float],
    lambda_energy: float = 0.10,
    lambda_latency: float = 0.05,
    lambda_regret: float = 0.20,
    accuracy_gains: Optional[list[float]] = None,
) -> dict[tuple[int, int], float]:
    """
    Construct a QUBO matrix for the stage-selection problem.

    Variables
    ---------
    x_s ∈ {0, 1}: whether stage s is activated.

    Objective (to minimise)
    -----------------------
    Σ_s [ -accuracy_gain_s · x_s
          + λ_E · energy_s · x_s
          + λ_L · latency_s · x_s ]
    + λ_R · Σ_{s < t} x_s · x_t    (interaction: penalise co-activation)

    This encodes the trade-off: high-accuracy stages reduce the objective
    (negative diagonal) but add cost; the interaction term penalises
    running multiple stages simultaneously (which happens during escalation).

    Parameters
    ----------
    energy_costs:
        List of per-stage energy costs in Joules, indexed by StageID.
    latency_costs:
        List of per-stage latency costs in ms, indexed by StageID.
    lambda_energy:
        λ_E — energy penalty weight.
    lambda_latency:
        λ_L — latency penalty weight.
    lambda_regret:
        λ_R — escalation regret penalty (off-diagonal interaction).
    accuracy_gains:
        Optional list of per-stage accuracy gain values.  Defaults to
        linearly increasing gains [0.2, 0.4, 0.6, 0.8, 1.0] if None.

    Returns
    -------
    dict[tuple[int,int], float]
        Upper-triangular QUBO dict suitable for ``QUBOSolver.solve()``.
    """
    n = len(energy_costs)
    if len(latency_costs) != n:
        raise ValueError("energy_costs and latency_costs must have equal length.")

    if accuracy_gains is None:
        # Default: linearly increasing quality from cheapest to most expensive.
        accuracy_gains = [(i + 1) / n for i in range(n)]

    Q: dict[tuple[int, int], float] = {}

    # Diagonal: per-stage cost vs. accuracy benefit
    for s in range(n):
        diag_val = (
            -accuracy_gains[s]
            + lambda_energy * energy_costs[s]
            + lambda_latency * latency_costs[s]
        )
        Q[(s, s)] = Q.get((s, s), 0.0) + diag_val

    # Off-diagonal: regret penalty for co-activating pairs of stages
    for s in range(n):
        for t in range(s + 1, n):
            Q[(s, t)] = Q.get((s, t), 0.0) + lambda_regret

    return Q
