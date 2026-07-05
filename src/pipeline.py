"""Canonical pipeline wiring for the EMBER cascade."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.config import load_config as load_validated_config
from src.budget import BudgetTracker
from src.experts.stage4 import Stage4ExpertSelection
from src.router.cascade import CascadeRouter
from src.router.eaar import EnergyAwareAdaptiveRouter, build_eaar_router
from src.stages.stage0 import Stage0Reflex
from src.stages.stage1 import Stage1Knowledge
from src.stages.stage2 import Stage2Reasoning
from src.stages.stage3 import Stage3PINN
from src.types import Answer, Query
from src.verifier.gate import ThresholdGate
from src.verifier.base import BaseVerifier
from src.verifier.learned import LearnedVerifier
from src.verifier.rule_based import RuleBasedVerifier


@dataclass(frozen=True)
class CanonicalPipeline:
    stages: list
    verifier: BaseVerifier
    gate: ThresholdGate
    budget: BudgetTracker
    router: CascadeRouter
    config: dict
    seed: int


def load_config(config_path: str | Path = "configs/default.yaml") -> dict:
    return load_validated_config(config_path)


def build_canonical_stages(config: dict | None = None, *, seed: int = 0) -> list:
    config = config or load_config()
    pinn_cfg = config.get("pinn", {})
    measurement_cfg = config.get("measurement", {})
    return [
        Stage0Reflex(
            flops_per_joule=float(measurement_cfg.get("flops_per_joule", 2.5e9)),
            flops_per_ms=float(measurement_cfg.get("flops_per_ms", 2.0e7)),
        ),
        Stage1Knowledge(
            flops_per_joule=float(measurement_cfg.get("flops_per_joule", 2.5e9)),
            flops_per_ms=float(measurement_cfg.get("flops_per_ms", 2.0e7)),
        ),
        Stage2Reasoning(
            flops_per_joule=float(measurement_cfg.get("flops_per_joule", 2.5e9)),
            flops_per_ms=float(measurement_cfg.get("flops_per_ms", 2.0e7)),
        ),
        Stage3PINN(
            hidden_dim=int(pinn_cfg.get("hidden_dim", 64)),
            alpha=float(pinn_cfg.get("alpha", 0.1)),
            n_collocation=int(pinn_cfg.get("n_collocation", 256)),
            timeout_seconds=float(pinn_cfg.get("timeout_seconds", 30.0)),
            flops_per_joule=float(measurement_cfg.get("flops_per_joule", 2.5e9)),
            flops_per_ms=float(measurement_cfg.get("flops_per_ms", 2.0e7)),
            seed=seed,
        ),
        Stage4ExpertSelection(
            flops_per_joule=float(measurement_cfg.get("flops_per_joule", 2.5e9)),
            flops_per_ms=float(measurement_cfg.get("flops_per_ms", 2.0e7)),
        ),
    ]


def build_canonical_pipeline(config_path: str | Path = "configs/default.yaml", *, seed: int = 0) -> CanonicalPipeline:
    config = load_config(config_path)
    verifier = LearnedVerifier.from_teacher(RuleBasedVerifier())
    gate = ThresholdGate(verifier=verifier, thresholds=dict(config.get("thresholds", {})))
    budget_cfg = config.get("budgets", {})
    budget = BudgetTracker(
        energy_budget_joules=float(budget_cfg.get("energy_joules", 0.5)),
        latency_budget_ms=float(budget_cfg.get("latency_ms", 2000.0)),
    )
    stages = build_canonical_stages(config, seed=seed)
    router = CascadeRouter(
        stages=stages,
        gate=gate,
        budget=budget,
        lambda_regret=float(config.get("lambdas", {}).get("regret", 0.20)),
    )
    return CanonicalPipeline(
        stages=stages,
        verifier=verifier,
        gate=gate,
        budget=budget,
        router=router,
        config=config,
        seed=seed,
    )


def build_eaar_pipeline(
    config_path: str | Path = "configs/default.yaml",
    *,
    seed: int = 0,
    validation_examples: list | None = None,
) -> EnergyAwareAdaptiveRouter:
    config = load_config(config_path)
    eaar_cfg = config.get("eaar", {})
    stages = build_canonical_stages(config, seed=seed)
    if validation_examples is None:
        raise ValueError("build_eaar_pipeline requires validation_examples.")
    verifier = LearnedVerifier.from_teacher(RuleBasedVerifier())
    return build_eaar_router(
        stages=stages,
        validation_examples=validation_examples,
        verifier=verifier,
        lambda_energy=float(eaar_cfg.get("lambda_energy", 0.10)),
        lambda_latency=float(eaar_cfg.get("lambda_latency", 0.05)),
        target_precision=float(eaar_cfg.get("target_precision", 0.80)),
    )


def route_query(text: str, *, config_path: str | Path = "configs/default.yaml", seed: int = 0) -> Answer:
    pipeline = build_canonical_pipeline(config_path, seed=seed)
    return pipeline.router.route(Query(text=text))


def run_demo_query(text: str, *, config_path: str | Path = "configs/default.yaml", seed: int = 0) -> dict:
    pipeline = build_canonical_pipeline(config_path, seed=seed)
    answer = pipeline.router.route(Query(text=text))
    return {
        "query": text,
        "answer": answer.text,
        "stage": answer.stage.name,
        "confidence": answer.confidence,
        "energy_joules": answer.energy_joules,
        "latency_ms": answer.latency_ms,
        "budget": pipeline.budget.summary(),
    }


__all__ = [
    "CanonicalPipeline",
    "load_config",
    "build_canonical_stages",
    "build_canonical_pipeline",
    "build_eaar_pipeline",
    "route_query",
    "run_demo_query",
]
