"""End-to-end interactive pipeline tester with full step-by-step verbose output.

Replicates BOTH EMBER pipelines so you can test any custom query and inspect every stage:
  1. Canonical 5-Stage Pipeline (synthetic_and_qubo / run_eval.py):
     - Feature extraction (15 non-semantic features)
     - DecisionTreeClassifier initial-stage prediction + exact split path
     - Sequential CascadeRouter trace (BudgetTracker -> Stage -> LearnedVerifier -> ThresholdGate)
     - EAAR 5-stage utility scoring, execution, and verifier check
  2. Real-Hardware Ollama Pipeline (real_pilot / run_real_pilot.py):
     - Loads ollama_pilot.yaml (qwen2.5:0.5b / 3b / 7b) + EnergyMeter
     - Calibrates (and caches) EAAR & LearnedQueryRouter on the 20% GSM8K+MMLU validation split
     - Runs EAAR (one-shot utility routing) and/or Cascade / baselines with step-by-step verbose logs

Usage:
    python scripts/test_pipeline.py --query "Solve the integral of x^2 dx"
    python scripts/test_pipeline.py --query "What is 17 * 24?" --pipeline real
    python scripts/test_pipeline.py --query "What is 17 * 24?" --pipeline both
    python scripts/test_pipeline.py   # interactive mode
"""

from __future__ import annotations

import argparse
import pickle
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import yaml
from sklearn.tree import DecisionTreeClassifier

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baselines.routers import AlwaysLargestModelRouter, FixedThresholdRouter
from src.budget import BudgetExceededError, BudgetTracker
from src.eval.datasets import QAExample, load_mixed_difficulty_benchmark, split_mixed_difficulty_benchmark
from src.eval.real_benchmarks import load_benchmark_suite
from src.eval.runner import _prediction_correct, _query
from src.pipeline import build_canonical_pipeline
from src.router.cascade import extract_query_features
from src.router.eaar import EnergyAwareAdaptiveRouter, build_eaar_router
from src.stages.base import BaseStage
from src.types import Answer, Query, StageID
from src.verifier.gate import ThresholdGate
from src.verifier.learned import LearnedVerifier
from src.verifier.rule_based import RuleBasedVerifier

from scripts.run_real_pilot import (
    LearnedQueryRouter,
    _build_ollama_stages,
    _calibrate_eaar_real,
    _split_val_eval,
)

FEATURE_NAMES = [
    "char_len",
    "word_len",
    "lexical_complexity",
    "reasoning_kw_count",
    "math_expr_count",
    "code_syntax_count",
    "entity_density",
    "est_reasoning_depth",
    "retrieval_complexity",
    "domain_general",
    "domain_code",
    "domain_math",
    "domain_physics",
    "domain_reasoning",
    "domain_retrieval",
]

CANONICAL_STAGE_NAMES = {
    0: "Stage 0: REFLEX",
    1: "Stage 1: KNOWLEDGE",
    2: "Stage 2: REASONING",
    3: "Stage 3: PINN",
    4: "Stage 4: EXPERT_SELECTION",
}

REAL_CACHE_PATH = REPO_ROOT / "scripts" / ".real_pilot_calibration_cache.pkl"


def _fmt_text(text: str, full: bool = False, limit: int = 240) -> str:
    cleaned = " ".join(text.split())
    if full or len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit] + " ... [truncated]"


# ---------------------------------------------------------------------------
# Shared feature display
# ---------------------------------------------------------------------------

def print_features(query: Query) -> list[float]:
    features = extract_query_features(query)
    print("\n[STEP 1] Feature Extraction (`extract_query_features`)")
    print(f"  Query    : {query.text}")
    print(f"  Metadata : {query.metadata}")
    for name, value in zip(FEATURE_NAMES, features):
        print(f"    {name:22s}: {value:.4f}")
    return features


# ---------------------------------------------------------------------------
# Verbose Cascade Tracer (works for both Canonical & Real-Hardware stages)
# ---------------------------------------------------------------------------

def run_verbose_cascade(
    query: Query,
    stages: list[BaseStage],
    gate: ThresholdGate,
    budget: BudgetTracker,
    start_idx: int,
    *,
    stage_labels: dict[int, str] | None = None,
    full_output: bool = False,
    raise_on_budget: bool = False,
) -> Answer:
    """Execute the sequential CascadeRouter logic with step-by-step verbose logging."""
    budget.reset()
    start_idx = max(0, min(start_idx, len(stages) - 1))
    print(f"  Initial Stage Index : {start_idx} ({_stage_label(stages[start_idx], stage_labels)})")
    print(
        f"  Budgets             : energy={budget.energy_budget_joules:.4g} J, "
        f"latency={budget.latency_budget_ms:.4g} ms"
    )

    best_answer: Answer | None = None
    escalations = 0

    for idx in range(start_idx, len(stages)):
        stage = stages[idx]
        label = _stage_label(stage, stage_labels)
        print(f"\n  --> Attempting {label}")

        # 1. Stage generation
        answer = stage.generate(query)
        print(f"      Output       : {_fmt_text(answer.text, full=full_output)}")
        print(f"      Cost         : energy={answer.energy_joules:.4e} J, latency={answer.latency_ms:.3f} ms")

        # 2. Budget tracking
        try:
            budget.record(answer)
            print(
                f"      Budget Used  : energy={budget.total_energy_joules:.4e}/{budget.energy_budget_joules:.4g} J, "
                f"latency={budget.total_latency_ms:.3f}/{budget.latency_budget_ms:.4g} ms"
            )
        except BudgetExceededError as exc:
            print(f"      Budget Check : EXCEEDED ({exc})")
            if raise_on_budget or best_answer is None:
                if best_answer is not None:
                    best_answer.escalation_count = escalations
                    return best_answer
                answer.escalation_count = escalations
                return answer
            best_answer.escalation_count = escalations
            return best_answer

        # 3. Verifier + Gate decision
        accepted = gate.check(query, answer)
        best_answer = answer
        threshold = gate.threshold_for_stage(stage.stage_id)

        print(
            f"      Verifier     : confidence={answer.confidence:.4f} "
            f"(threshold tau={threshold:.4f})"
        )
        if accepted:
            print("      Gate Decision: ACCEPTED (stopping cascade)")
            answer.escalation_count = escalations
            return answer

        if idx < len(stages) - 1:
            escalations += 1
            print(f"      Gate Decision: REJECTED -> escalating to next stage (escalations={escalations})")
        else:
            print("      Gate Decision: REJECTED at final stage (returning last answer)")

    assert best_answer is not None
    best_answer.escalation_count = escalations
    return best_answer


def _stage_label(stage: BaseStage, stage_labels: dict[int, str] | None) -> str:
    if stage_labels and int(stage.stage_id) in stage_labels:
        return stage_labels[int(stage.stage_id)]
    return f"Stage {int(stage.stage_id)}: {stage.stage_id.name}"


# ---------------------------------------------------------------------------
# Canonical 5-Stage Pipeline
# ---------------------------------------------------------------------------

def train_decision_tree(
    stages: list[BaseStage],
    validation_examples: tuple[QAExample, ...],
) -> DecisionTreeClassifier:
    X_train: list[list[float]] = []
    y_train: list[int] = []
    for ex in validation_examples:
        q = _query(ex)
        X_train.append(extract_query_features(q))
        optimal_idx = 4
        for idx in range(5):
            if _prediction_correct(stages[idx].generate(q), ex):
                optimal_idx = idx
                break
        y_train.append(optimal_idx)

    clf = DecisionTreeClassifier(
        max_depth=5,
        class_weight={0: 1.0, 1: 1.0, 2: 2.0, 3: 2.0, 4: 2.0},
        random_state=42,
    )
    clf.fit(np.array(X_train), np.array(y_train))
    return clf


def print_decision_tree_step(clf: DecisionTreeClassifier, features: list[float]) -> int:
    x = np.array([features])
    pred_idx = int(clf.predict(x)[0])
    probs = clf.predict_proba(x)[0]

    print("\n[STEP 2A] Decision Tree Initial-Stage Prediction (Canonical Cascade)")
    print(f"  Predicted Stage : {CANONICAL_STAGE_NAMES.get(pred_idx, f'Stage {pred_idx}')}")
    prob_str = ", ".join(f"Stage {c}={p:.2%}" for c, p in zip(clf.classes_, probs) if p > 0)
    print(f"  Leaf Probs      : {prob_str}")

    tree = clf.tree_
    node_indicator = clf.decision_path(x)
    node_indices = node_indicator.indices[node_indicator.indptr[0] : node_indicator.indptr[1]]
    print("  Decision Path   :")
    for step, node_id in enumerate(node_indices):
        if tree.children_left[node_id] == tree.children_right[node_id]:
            counts = tree.value[node_id][0]
            print(f"    [Leaf {node_id}] -> Stage {pred_idx} (counts={counts.astype(int).tolist()})")
        else:
            feat_idx = int(tree.feature[node_id])
            threshold = float(tree.threshold[node_id])
            val = features[feat_idx]
            op = "<=" if val <= threshold else ">"
            print(f"    [Node {step + 1}] {FEATURE_NAMES[feat_idx]} ({val:.4f}) {op} {threshold:.4f}")
    return pred_idx


def run_eaar_verbose(
    eaar_router: EnergyAwareAdaptiveRouter,
    stages: list[BaseStage],
    query: Query,
    *,
    stage_labels: dict[int, str] | None = None,
    full_output: bool = False,
    step_tag: str = "[STEP 3]",
) -> Answer:
    print(f"\n{step_tag} EAAR One-Shot Utility Routing")
    print(
        f"  Weights: lambda_energy={eaar_router._lambda_energy}, "
        f"lambda_latency={eaar_router._lambda_latency}"
    )
    print(f"  {'Stage':28s} | {'Pred Acc':8s} | {'Pred E (J)':10s} | {'Pred L (ms)':11s} | {'Utility':8s}")
    print("  " + "-" * 76)

    for stage in stages:
        profile = eaar_router._calibration.stage_profiles[stage.stage_id]
        pred_acc = eaar_router._predicted_accuracy(stage, query)
        if eaar_router._feature_extractor is not None and profile.energy_model is not None:
            feats = [eaar_router._feature_extractor(query)]
            pred_e = max(0.0, float(profile.energy_model.predict(feats)[0]))
        else:
            domain = str(query.metadata.get("domain", "general"))
            pred_e = profile.domain_energy_joules.get(domain, profile.predicted_energy_joules)
        if eaar_router._feature_extractor is not None and profile.latency_model is not None:
            feats = [eaar_router._feature_extractor(query)]
            pred_l = max(0.0, float(profile.latency_model.predict(feats)[0]))
        else:
            domain = str(query.metadata.get("domain", "general"))
            pred_l = profile.domain_latency_ms.get(domain, profile.predicted_latency_ms)
        utility = eaar_router._score_stage(stage, query)
        label = _stage_label(stage, stage_labels)
        print(f"  {label:28s} | {pred_acc:8.3f} | {pred_e:10.3e} | {pred_l:11.3e} | {utility:8.4f}")

    answer = eaar_router.route(query)
    dec = eaar_router._last_decision
    assert dec is not None
    sel_label = stage_labels.get(int(dec.selected_stage), dec.selected_stage.name) if stage_labels else dec.selected_stage.name
    print(f"\n  Selected Stage : {sel_label}")
    print(f"  Output         : {_fmt_text(answer.text, full=full_output)}")
    print(f"  Measured Cost  : energy={answer.energy_joules:.4e} J, latency={answer.latency_ms:.3f} ms")
    print(
        f"  Verifier       : confidence={dec.confidence:.4f} vs calibrated threshold={dec.threshold:.4f} "
        f"-> escalated={dec.escalated}"
    )
    return answer


def run_canonical_pipeline_test(
    query: Query,
    features: list[float],
    clf: DecisionTreeClassifier,
    canonical_pipe,
    canonical_eaar: EnergyAwareAdaptiveRouter,
    *,
    full_output: bool = False,
) -> None:
    print("\n" + "#" * 80)
    print("CANONICAL 5-STAGE PIPELINE (synthetic_and_qubo)")
    print("#" * 80)

    start_idx = print_decision_tree_step(clf, features)

    print("\n[STEP 2B] Sequential Cascade Execution (with Verifier + Gate + Budget)")
    cascade_ans = run_verbose_cascade(
        query,
        stages=canonical_pipe.stages,
        gate=canonical_pipe.gate,
        budget=canonical_pipe.budget,
        start_idx=start_idx,
        stage_labels=CANONICAL_STAGE_NAMES,
        full_output=full_output,
        raise_on_budget=False,
    )
    print(
        f"\n  Cascade Final  : stage={cascade_ans.stage.name}, conf={cascade_ans.confidence:.4f}, "
        f"escalations={cascade_ans.escalation_count}, energy={cascade_ans.energy_joules:.4e} J, "
        f"latency={cascade_ans.latency_ms:.3f} ms"
    )

    run_eaar_verbose(
        canonical_eaar,
        canonical_pipe.stages,
        query,
        stage_labels=CANONICAL_STAGE_NAMES,
        full_output=full_output,
        step_tag="[STEP 2C]",
    )


# ---------------------------------------------------------------------------
# Real-Hardware Ollama Pipeline
# ---------------------------------------------------------------------------

def _check_ollama_reachable(base_url: str, timeout: float = 3.0) -> tuple[bool, str]:
    url = base_url.rstrip("/") + "/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return (resp.status == 200, f"HTTP {resp.status}")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return (False, str(exc))


def _resolve_real_config_path() -> Path:
    candidates = [
        REPO_ROOT / "configs" / "ollama_pilot.yaml",
        REPO_ROOT / "results-for-vedant" / "real_pilot" / "ollama_pilot.yaml",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("Could not find ollama_pilot.yaml in configs/ or results-for-vedant/real_pilot/.")


def setup_real_pipeline(recalibrate: bool = False):
    cfg_path = _resolve_real_config_path()
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    base_url = str(cfg.get("ollama", {}).get("base_url", "http://127.0.0.1:11434"))
    ok, status_msg = _check_ollama_reachable(base_url)
    if not ok:
        raise ConnectionError(
            f"Ollama is not reachable at {base_url} ({status_msg}). "
            "Start Ollama (`ollama serve`) and ensure qwen2.5:0.5b, qwen2.5:3b, qwen2.5:7b are pulled."
        )

    stages = _build_ollama_stages(cfg)
    verifier = LearnedVerifier.from_teacher(RuleBasedVerifier())
    lambdas = cfg.get("lambdas", {})
    eaar_cfg = cfg.get("eaar", {})
    lambda_energy = float(lambdas.get("energy", 0.0045))
    lambda_latency = float(lambdas.get("latency", 0.00001))
    target_precision = float(eaar_cfg.get("target_precision", 0.70))

    if REAL_CACHE_PATH.exists() and not recalibrate:
        print(f"Loading cached real-hardware calibration from {REAL_CACHE_PATH} ...")
        with REAL_CACHE_PATH.open("rb") as fh:
            cached = pickle.load(fh)
        calibration = cached["calibration"]
        learned_router = cached["learned_router"]
        # Reattach live Ollama stages & meter
        learned_router._stages = stages
    else:
        print("Calibrating real-hardware pipeline on 20% GSM8K+MMLU validation split (this runs Ollama)...")
        examples = load_benchmark_suite(("gsm8k", "mmlu"), limit_per_benchmark=100)
        val_examples, _ = _split_val_eval(examples, float(eaar_cfg.get("val_fraction", 0.20)))
        calibration = _calibrate_eaar_real(
            stages,
            val_examples,
            verifier,
            target_precision=target_precision,
            lambda_energy=lambda_energy,
            lambda_latency=lambda_latency,
        )
        learned_router = LearnedQueryRouter(stages=stages, val_examples=val_examples)
        with REAL_CACHE_PATH.open("wb") as fh:
            pickle.dump({"calibration": calibration, "learned_router": learned_router}, fh)
        print(f"Saved real-hardware calibration cache to {REAL_CACHE_PATH}")

    eaar_router = EnergyAwareAdaptiveRouter(
        stages=stages,
        calibration=calibration,
        verifier=verifier,
        lambda_energy=lambda_energy,
        lambda_latency=lambda_latency,
        feature_extractor=extract_query_features,
    )
    return cfg, stages, verifier, eaar_router, learned_router


def run_real_pipeline_test(
    query_text: str,
    max_tokens: int,
    real_router_choice: str,
    cfg: dict,
    stages,
    verifier: LearnedVerifier,
    eaar_router: EnergyAwareAdaptiveRouter,
    learned_router: LearnedQueryRouter,
    *,
    full_output: bool = False,
) -> None:
    # Replicate _query_for_example from scripts/run_real_pilot.py (metadata only sets max_tokens)
    real_query = Query(text=query_text, metadata={"max_tokens": max_tokens})
    stage_labels = {int(s.stage_id): f"Stage {int(s.stage_id)}: {s.stage_id.name} ({s.model})" for s in stages}

    print("\n" + "#" * 80)
    print("REAL-HARDWARE OLLAMA PIPELINE (real_pilot)")
    print("#" * 80)
    print(f"  Ollama URL : {cfg.get('ollama', {}).get('base_url')}")
    print(f"  Models     : {', '.join(stage_labels.values())}")
    print(f"  Note       : In real_pilot, query.metadata only sets max_tokens={max_tokens} (domain/difficulty default).")

    if real_router_choice in ("eaar", "all"):
        run_eaar_verbose(
            eaar_router,
            stages,
            real_query,
            stage_labels=stage_labels,
            full_output=full_output,
            step_tag="[STEP 3A]",
        )

    if real_router_choice in ("cascade", "all"):
        print("\n[STEP 3B] Real-Hardware Sequential Cascade")
        wc = len(real_query.text.split())
        start_idx = 0 if wc < 45 else min(1, len(stages) - 1)
        print(f"  Word-Count Heuristic: word_count={wc} -> start_idx={start_idx}")
        budgets = cfg.get("budgets", {})
        budget = BudgetTracker(
            energy_budget_joules=float(budgets.get("energy_joules", 2000.0)),
            latency_budget_ms=float(budgets.get("latency_ms", 120000.0)),
        )
        gate = ThresholdGate(verifier=verifier, thresholds=dict(cfg.get("thresholds", {})))
        ans = run_verbose_cascade(
            real_query,
            stages=stages,
            gate=gate,
            budget=budget,
            start_idx=start_idx,
            stage_labels=stage_labels,
            full_output=full_output,
            raise_on_budget=False,
        )
        print(
            f"\n  Cascade Final  : stage={ans.stage.name}, conf={ans.confidence:.4f}, "
            f"escalations={ans.escalation_count}, energy={ans.energy_joules:.4f} J, latency={ans.latency_ms:.1f} ms"
        )

    if real_router_choice in ("learned_router", "all"):
        print("\n[STEP 3C] Binary LearnedQueryRouter (0.5B vs 7B LogisticRegression)")
        ans = learned_router.route(real_query)
        print(f"  Selected Stage : {stage_labels.get(int(ans.stage), ans.stage.name)}")
        print(f"  Output         : {_fmt_text(ans.text, full=full_output)}")
        print(f"  Measured Cost  : energy={ans.energy_joules:.4f} J, latency={ans.latency_ms:.1f} ms")

    if real_router_choice in ("fixed_threshold", "all"):
        print("\n[STEP 3D] FixedThresholdRouter")
        default_tau = float(cfg.get("thresholds", {}).get("fixed_default", 0.45))
        router = FixedThresholdRouter(stages=stages, default_threshold=default_tau)
        ans = router.route(real_query)
        print(f"  Threshold      : {default_tau}")
        print(f"  Selected Stage : {stage_labels.get(int(ans.stage), ans.stage.name)}")
        print(f"  Output         : {_fmt_text(ans.text, full=full_output)}")
        print(f"  Measured Cost  : energy={ans.energy_joules:.4f} J, latency={ans.latency_ms:.1f} ms")

    if real_router_choice in ("always_largest", "all"):
        print("\n[STEP 3E] AlwaysLargestModelRouter")
        router = AlwaysLargestModelRouter(stages=stages)
        ans = router.route(real_query)
        print(f"  Selected Stage : {stage_labels.get(int(ans.stage), ans.stage.name)}")
        print(f"  Output         : {_fmt_text(ans.text, full=full_output)}")
        print(f"  Measured Cost  : energy={ans.energy_joules:.4f} J, latency={ans.latency_ms:.1f} ms")


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", "-q", type=str, default=None, help="Query text to test.")
    parser.add_argument(
        "--pipeline",
        type=str,
        default="both",
        choices=["canonical", "real", "both"],
        help="Which pipeline(s) to run (default: both).",
    )
    parser.add_argument(
        "--real-router",
        type=str,
        default="eaar",
        choices=["eaar", "cascade", "learned_router", "fixed_threshold", "always_largest", "all"],
        help="Which router(s) to run in the real-hardware pipeline (default: eaar).",
    )
    parser.add_argument(
        "--domain",
        type=str,
        default="general",
        choices=["general", "code", "math", "physics", "reasoning", "retrieval"],
        help="Domain metadata for the canonical pipeline (default: general).",
    )
    parser.add_argument(
        "--difficulty",
        type=str,
        default="medium",
        choices=["easy", "medium", "hard"],
        help="Difficulty metadata for the canonical pipeline (default: medium).",
    )
    parser.add_argument("--max-tokens", type=int, default=512, help="Max tokens for Ollama (default: 512).")
    parser.add_argument("--recalibrate", action="store_true", help="Force recalibration of real-hardware cache.")
    parser.add_argument("--full-output", action="store_true", help="Print full generated text without truncation.")
    args = parser.parse_args(argv)

    canonical_pipe = None
    canonical_clf = None
    canonical_eaar = None
    if args.pipeline in ("canonical", "both"):
        print("Setting up canonical 5-stage pipeline (40% validation split)...")
        dataset = load_mixed_difficulty_benchmark()
        val_examples, _ = split_mixed_difficulty_benchmark(dataset, validation_fraction=0.40, seed=0)
        canonical_pipe = build_canonical_pipeline(seed=0)
        canonical_clf = train_decision_tree(canonical_pipe.stages, val_examples)
        canonical_eaar = build_eaar_router(
            stages=canonical_pipe.stages,
            validation_examples=val_examples,
            verifier=canonical_pipe.verifier,
            lambda_energy=0.10,
            lambda_latency=0.05,
            target_precision=0.80,
        )

    real_bundle = None
    if args.pipeline in ("real", "both"):
        try:
            real_bundle = setup_real_pipeline(recalibrate=args.recalibrate)
        except ConnectionError as exc:
            print(f"\n[WARN] Real-hardware pipeline unavailable: {exc}")
            if args.pipeline == "real":
                return 1
            print("[WARN] Continuing with canonical pipeline only.")

    def _run_for_text(text: str) -> None:
        query = Query(text=text, metadata={"domain": args.domain, "difficulty": args.difficulty})
        print("\n" + "=" * 80)
        print(f"TEST QUERY: {text}")
        print("=" * 80)
        features = print_features(query)

        if canonical_pipe is not None and canonical_clf is not None and canonical_eaar is not None:
            run_canonical_pipeline_test(
                query,
                features,
                canonical_clf,
                canonical_pipe,
                canonical_eaar,
                full_output=args.full_output,
            )

        if real_bundle is not None:
            cfg, stages, verifier, eaar_router, learned_router = real_bundle
            run_real_pipeline_test(
                text,
                args.max_tokens,
                args.real_router,
                cfg,
                stages,
                verifier,
                eaar_router,
                learned_router,
                full_output=args.full_output,
            )

    if args.query is not None:
        _run_for_text(args.query)
        return 0

    print("\nInteractive mode. Enter a query and press Enter (or 'quit' to exit).")
    while True:
        try:
            text = input("\nQuery> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text or text.lower() in {"quit", "exit", "q"}:
            break
        _run_for_text(text)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
