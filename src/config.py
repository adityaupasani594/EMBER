"""Configuration loading and validation for EMBER."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def _require(mapping: dict[str, Any], key: str, section: str) -> Any:
    if key not in mapping:
        raise ValueError(f"Missing required key '{section}.{key}'.")
    return mapping[key]


def _validate_probability(value: Any, name: str) -> float:
    if not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric, got {type(value).__name__}.")
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value!r}.")
    return value


def _validate_positive(value: Any, name: str) -> float:
    if not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric, got {type(value).__name__}.")
    value = float(value)
    if value <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}.")
    return value


def validate_config(config: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(config, dict):
        raise ValueError("Config must be a mapping.")

    thresholds = _require(config, "thresholds", "root")
    budgets = _require(config, "budgets", "root")
    lambdas = _require(config, "lambdas", "root")
    pinn = _require(config, "pinn", "root")
    qubo = _require(config, "qubo", "root")
    measurement = _require(config, "measurement", "root")
    eaar = _require(config, "eaar", "root")

    if not isinstance(thresholds, dict):
        raise ValueError("thresholds must be a mapping.")
    for idx in range(5):
        key = f"tau_{idx}"
        _validate_probability(_require(thresholds, key, "thresholds"), f"thresholds.{key}")

    if not isinstance(budgets, dict):
        raise ValueError("budgets must be a mapping.")
    _validate_positive(_require(budgets, "energy_joules", "budgets"), "budgets.energy_joules")
    _validate_positive(_require(budgets, "latency_ms", "budgets"), "budgets.latency_ms")

    if not isinstance(lambdas, dict):
        raise ValueError("lambdas must be a mapping.")
    for key in ("energy", "latency", "regret"):
        value = _require(lambdas, key, "lambdas")
        if not isinstance(value, (int, float)):
            raise ValueError(f"lambdas.{key} must be numeric, got {type(value).__name__}.")
        if float(value) < 0.0:
            raise ValueError(f"lambdas.{key} must be >= 0, got {value!r}.")

    if not isinstance(pinn, dict):
        raise ValueError("pinn must be a mapping.")
    _validate_probability(_require(pinn, "alpha", "pinn"), "pinn.alpha")
    _validate_positive(_require(pinn, "hidden_dim", "pinn"), "pinn.hidden_dim")
    _validate_positive(_require(pinn, "n_collocation", "pinn"), "pinn.n_collocation")
    _validate_positive(_require(pinn, "timeout_seconds", "pinn"), "pinn.timeout_seconds")

    if not isinstance(qubo, dict):
        raise ValueError("qubo must be a mapping.")
    _validate_positive(_require(qubo, "num_sweeps", "qubo"), "qubo.num_sweeps")
    _validate_positive(_require(qubo, "num_reads", "qubo"), "qubo.num_reads")
    beta_schedule_type = _require(qubo, "beta_schedule_type", "qubo")
    if beta_schedule_type not in {"geometric", "linear"}:
        raise ValueError("qubo.beta_schedule_type must be 'geometric' or 'linear'.")
    _validate_positive(_require(qubo, "beta_range_min", "qubo"), "qubo.beta_range_min")
    _validate_positive(_require(qubo, "beta_range_max", "qubo"), "qubo.beta_range_max")

    seed = qubo.get("seed")
    if seed is not None and not isinstance(seed, int):
        raise ValueError("qubo.seed must be an integer or null.")

    if not isinstance(measurement, dict):
        raise ValueError("measurement must be a mapping.")
    method = _require(measurement, "methodology", "measurement")
    if method != "flops_estimate":
        raise ValueError("measurement.methodology must be 'flops_estimate'.")
    _validate_positive(_require(measurement, "flops_per_joule", "measurement"), "measurement.flops_per_joule")
    _validate_positive(_require(measurement, "flops_per_ms", "measurement"), "measurement.flops_per_ms")

    if not isinstance(eaar, dict):
        raise ValueError("eaar must be a mapping.")
    for key in ("lambda_energy", "lambda_latency", "validation_fraction", "target_precision"):
        value = _require(eaar, key, "eaar")
        if not isinstance(value, (int, float)):
            raise ValueError(f"eaar.{key} must be numeric, got {type(value).__name__}.")
    if float(eaar["lambda_energy"]) < 0.0:
        raise ValueError("eaar.lambda_energy must be >= 0.")
    if float(eaar["lambda_latency"]) < 0.0:
        raise ValueError("eaar.lambda_latency must be >= 0.")
    if not 0.0 < float(eaar["validation_fraction"]) < 1.0:
        raise ValueError("eaar.validation_fraction must be in (0, 1).")
    if not 0.0 < float(eaar["target_precision"]) <= 1.0:
        raise ValueError("eaar.target_precision must be in (0, 1].")

    return config


def load_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    return validate_config(config)
