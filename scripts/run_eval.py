"""Run the bundled evaluation suite across routers, seeds, and ablations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable
import numpy as np

from src.baselines import AlwaysLargestModelRouter, FixedThresholdRouter, RandomStageRouter
from src.eval.datasets import QAExample, load_mixed_difficulty_benchmark, split_mixed_difficulty_benchmark
from src.eval.plots import plot_pareto_curves
from src.eval.runner import EvaluationRun, evaluate_suite, write_aggregates_json, write_pareto_json, write_records_csv
from src.router.base import RoutingPolicy
from src.pipeline import build_canonical_pipeline, build_eaar_pipeline
from src.types import StageID, Query, Answer
from src.budget import BudgetExceededError


def cache_validation_results(router: RoutingPolicy, examples: list[QAExample]) -> list[dict]:
    cached = []
    from src.eval.runner import _query, _prediction_correct
    
    for ex in examples:
        query = _query(ex)
        pred_idx = router._predict_stage_index(query)
        esc_idx = router._get_escalation_target_index(pred_idx, query)
        
        stages_data = {}
        for idx, stage in enumerate(router._stages):
            ans = stage.generate(query)
            router.gate.check(query, ans)
            correct = _prediction_correct(ans, ex)
            stages_data[idx] = {
                "confidence": ans.confidence or 0.0,
                "correct": correct,
                "energy": ans.energy_joules,
            }
            
        cached.append({
            "pred_idx": pred_idx,
            "esc_idx": esc_idx,
            "stages": stages_data,
            "query": query,
        })
    return cached


def simulate_cascade(cached_data: list[dict], thresholds: list[float]) -> tuple[float, float, float, list[int]]:
    total = len(cached_data)
    correct_count = 0
    total_energy = 0.0
    escalation_count = 0
    executed_counts = [0] * 5
    
    for item in cached_data:
        pred_idx = item["pred_idx"]
        esc_idx = item["esc_idx"]
        
        pred_stage_data = item["stages"][pred_idx]
        
        if pred_stage_data["confidence"] >= thresholds[pred_idx]:
            correct_count += int(pred_stage_data["correct"])
            total_energy += pred_stage_data["energy"]
            executed_counts[pred_idx] += 1
        else:
            esc_stage_data = item["stages"][esc_idx]
            correct_count += int(esc_stage_data["correct"])
            total_energy += pred_stage_data["energy"] + esc_stage_data["energy"]
            escalation_count += 1
            executed_counts[esc_idx] += 1
            
    return (correct_count / total, total_energy / total, escalation_count / total, executed_counts)


def tune_cascade_thresholds(
    router: RoutingPolicy,
    validation_examples: tuple[QAExample, ...],
) -> dict[str, float]:
    print("Caching validation split results for threshold tuning...")
    cached_data = cache_validation_results(router, list(validation_examples))
    
    candidate_vals = [0.0, 0.5, 0.8, 0.9, 0.95, 1.0]
    
    best_thresholds = [0.0, 0.0, 0.0, 0.0, 0.70]
    best_acc = -1.0
    best_score = -999.0
    best_energy = 999.0
    found_optimal = False
    
    for t0 in candidate_vals:
        for t1 in candidate_vals:
            for t2 in candidate_vals:
                for t3 in candidate_vals:
                    thresholds = [t0, t1, t2, t3, 0.70]
                    acc, energy, esc_rate, counts = simulate_cascade(cached_data, thresholds)
                    
                    used_stages = sum(1 for c in counts if c > 0)
                    diversity_penalty = 0.05 * (5 - used_stages)
                    score = acc - diversity_penalty
                    
                    if energy <= 2.45e-5:
                        if score > best_score or (abs(score - best_score) < 1e-9 and energy < best_energy):
                            best_score = score
                            best_acc = acc
                            best_energy = energy
                            best_thresholds = thresholds
                            found_optimal = True
                            
    if found_optimal:
        print(f"Optimal validation thresholds found: {[round(t, 2) for t in best_thresholds]}")
        print(f"Tuned validation split metrics: accuracy={best_acc:.2%}, average_energy={best_energy:.6e} J")
    else:
        print("No optimal threshold combination satisfying budget constraint found. Using safe baseline [0.0, 0.0, 0.0, 0.0, 0.70].")
        best_thresholds = [0.0, 0.0, 0.0, 0.0, 0.70]
        
    return {
        "tau_0": best_thresholds[0],
        "tau_1": best_thresholds[1],
        "tau_2": best_thresholds[2],
        "tau_3": best_thresholds[3],
        "tau_4": best_thresholds[4],
    }


def make_tuned_cascade(
    seed: int,
    tuned_thresholds: dict[str, float],
    predictor: Callable[[Query], int] | None = None,
) -> RoutingPolicy:
    pipeline = build_canonical_pipeline(seed=seed)
    for key, val in tuned_thresholds.items():
        pipeline.router.gate._thresholds[key] = val
    pipeline.router._predictor = predictor
    return pipeline.router


def make_cascade_no_gating(
    seed: int,
    predictor: Callable[[Query], int] | None = None,
) -> RoutingPolicy:
    pipeline = build_canonical_pipeline(seed=seed)
    for key in pipeline.router.gate._thresholds:
        pipeline.router.gate._thresholds[key] = 0.0
    pipeline.router._predictor = predictor
    return pipeline.router


def make_cascade_no_prediction(seed: int, tuned_thresholds: dict[str, float]) -> RoutingPolicy:
    pipeline = build_canonical_pipeline(seed=seed)
    for key, val in tuned_thresholds.items():
        pipeline.router.gate._thresholds[key] = val
    pipeline.router._predict_stage_index = lambda query: 0
    return pipeline.router


def make_sequential_cascade(seed: int, seq_class) -> RoutingPolicy:
    pipeline = build_canonical_pipeline(seed=seed)
    return seq_class(
        stages=pipeline.router._stages,
        gate=pipeline.router.gate,
        budget=pipeline.router.budget,
        raise_on_budget=pipeline.router._raise_on_budget
    )


def build_router_factories(
    validation_examples: tuple[QAExample, ...],
    tuned_thresholds: dict[str, float] | None = None,
    predictor: Callable[[Query], int] | None = None,
) -> dict[str, Callable[[int], RoutingPolicy]]:
    if tuned_thresholds is None:
        tuned_thresholds = {
            "tau_0": 0.90,
            "tau_1": 0.85,
            "tau_2": 0.80,
            "tau_3": 0.75,
            "tau_4": 0.70,
        }
    
    class SequentialCascadeRouter(RoutingPolicy):
        def __init__(self, stages, gate, budget, raise_on_budget=False):
            self._stages = list(stages)
            self.gate = gate
            self.budget = budget
            self._raise_on_budget = raise_on_budget
            
        def route(self, query: Query) -> Answer:
            self.budget.reset()
            last_ans = None
            for idx, stage in enumerate(self._stages):
                ans = stage.generate(query)
                try:
                    self.budget.record(ans)
                except BudgetExceededError:
                    if self._raise_on_budget:
                        raise
                    if last_ans is not None:
                        last_ans.predicted_stage = self._stages[0].stage_id
                        last_ans.executed_stage = self._stages[idx-1].stage_id
                        last_ans.escalation_occurred = (idx-1 > 0)
                        last_ans.escalation_count = idx-1
                        return last_ans
                    return ans
                
                last_ans = ans
                accepted = self.gate.check(query, ans)
                
                ans.predicted_stage = self._stages[0].stage_id
                ans.executed_stage = stage.stage_id
                ans.escalation_occurred = (idx > 0)
                ans.escalation_count = idx
                
                if accepted:
                    ans.energy_joules = self.budget.total_energy_joules
                    ans.latency_ms = self.budget.total_latency_ms
                    return ans
            
            last_ans.energy_joules = self.budget.total_energy_joules
            last_ans.latency_ms = self.budget.total_latency_ms
            return last_ans

    return {
        "cascade": lambda seed: make_tuned_cascade(seed, tuned_thresholds, predictor),
        "cascade_no_gating": lambda seed: make_cascade_no_gating(seed, predictor),
        "cascade_no_prediction": lambda seed: make_cascade_no_prediction(seed, tuned_thresholds),
        "sequential_cascade": lambda seed: make_sequential_cascade(seed, SequentialCascadeRouter),
        "always_largest": lambda seed: AlwaysLargestModelRouter(),
        "fixed_threshold": lambda seed: FixedThresholdRouter(),
    }


def _write_execution_trace(run: EvaluationRun, output_dir: Path) -> None:
    cascade_records = [r for r in run.records if r.router_name == "cascade" and r.seed == 0]
    trace = []
    
    for r in cascade_records:
        if r.escalation_occurred:
            models_executed = [r.predicted_stage, r.executed_stage]
        else:
            models_executed = [r.predicted_stage]
            
        trace.append({
            "query_id": r.query_id,
            "predicted_stage": r.predicted_stage,
            "executed_stage": r.executed_stage,
            "models_executed": models_executed,
            "escalation_occurred": r.escalation_occurred,
            "energy": r.energy_joules,
            "latency": r.latency_ms,
        })
        
    trace_path = output_dir / "execution_trace.json"
    with trace_path.open("w", encoding="utf-8") as handle:
        json.dump(trace, handle, indent=2)
    print(f"Per-query execution trace written to {trace_path}")


def _report_ablation_and_statistics(run: EvaluationRun, output_dir: Path, tuned_thresholds: dict[str, float]) -> None:
    from collections import defaultdict
    
    router_aggregates = defaultdict(list)
    for agg in run.aggregates:
        router_aggregates[agg.router_name].append(agg)
        
    print("\n" + "="*105)
    print("                      EMBER ABLATION & ROUTER COMPARISONS (10 SEEDS SUMMARY)")
    print("="*105)
    print(f"{'Configuration (Router)':30} | {'Accuracy (%)':15} | {'Mean Energy (J)':18} | {'Mean Latency (ms)':18} | {'Escalation Rate':15}")
    print("-" * 105)
    
    summary_data = {
        "dataset": run.dataset.name,
        "n_records": len(run.records),
        "n_aggregates": len(run.aggregates),
        "pareto_energy_count": len(run.pareto_energy),
        "pareto_latency_count": len(run.pareto_latency),
        "tuned_thresholds": tuned_thresholds,
        "ablation_metrics": {},
        "confusion_matrix": {}
    }
    
    for name in sorted(router_aggregates.keys()):
        aggs = router_aggregates[name]
        accs = [a.accuracy * 100 for a in aggs]
        energies = [a.mean_energy_joules for a in aggs]
        latencies = [a.mean_latency_ms for a in aggs]
        esc_rates = [a.escalation_rate * 100 for a in aggs]
        
        acc_str = f"{np.mean(accs):.2f} ± {np.std(accs):.2f}%"
        energy_str = f"{np.mean(energies):.3e} ± {np.std(energies):.3e}"
        latency_str = f"{np.mean(latencies):.3e} ± {np.std(latencies):.3e}"
        esc_str = f"{np.mean(esc_rates):.2f}%" if np.mean(esc_rates) > 0.0 else "0.00%"
        
        print(f"{name:30} | {acc_str:15} | {energy_str:18} | {latency_str:18} | {esc_str:15}")
        
        summary_data["ablation_metrics"][name] = {
            "accuracy_mean": float(np.mean(accs) / 100.0),
            "accuracy_std": float(np.std(accs) / 100.0),
            "energy_mean": float(np.mean(energies)),
            "energy_std": float(np.std(energies)),
            "latency_mean": float(np.mean(latencies)),
            "latency_std": float(np.std(latencies)),
            "escalation_rate_mean": float(np.mean(esc_rates) / 100.0),
        }
        
    print("="*105)
    
    # Confusion Matrix (using seed 0 records for cascade to show a clear representative profile)
    cascade_records = [r for r in run.records if r.router_name == "cascade" and r.seed == 0]
    if cascade_records:
        stages = ["REFLEX", "KNOWLEDGE", "REASONING", "DEEP_REASON", "EXPERT_SELECT"]
        matrix = {pred: {exec_st: 0 for exec_st in stages} for pred in stages}
        
        for r in cascade_records:
            pred = r.predicted_stage
            exec_st = r.executed_stage
            if pred in matrix and exec_st in matrix[pred]:
                matrix[pred][exec_st] += 1
                
        summary_data["confusion_matrix"] = matrix
        
        header_title = "Predicted \\ Executed"
        print(f"{header_title:20} | " + " | ".join(f"{s:14}" for s in stages))
        print("-" * 105)
        for pred in stages:
            row_str = f"{pred:20} | " + " | ".join(f"{matrix[pred][exec_st]:14}" for exec_st in stages)
            print(row_str)
        print("="*105 + "\n")
        
        # Compute and print per-stage execution metrics for cascade (seed 0)
        print("Cascade Per-Stage Execution Metrics (Seed 0):")
        print(f"{'Stage':15} | {'Count':6} | {'% of Queries':12} | {'Accuracy':10} | {'Mean Energy (J)':16} | {'Mean Latency (ms)':18}")
        print("-" * 90)
        
        per_stage_metrics = {}
        for s in stages:
            stage_records = [r for r in cascade_records if r.executed_stage == s]
            count = len(stage_records)
            pct = count / len(cascade_records) if cascade_records else 0.0
            
            if count > 0:
                acc = sum(1 for r in stage_records if r.correct) / count
                mean_energy = np.mean([r.energy_joules for r in stage_records])
                mean_latency = np.mean([r.latency_ms for r in stage_records])
            else:
                acc = 0.0
                mean_energy = 0.0
                mean_latency = 0.0
                
            per_stage_metrics[s] = {
                "count": count,
                "percentage": pct,
                "accuracy": acc,
                "mean_energy_joules": mean_energy,
                "mean_latency_ms": mean_latency
            }
            
            print(f"{s:15} | {count:6d} | {pct:12.2%} | {acc:10.2%} | {mean_energy:16.3e} | {mean_latency:18.3e}")
        print("-" * 90)
        
        print("Stage Utilization Histogram:")
        for s in stages:
            pct = per_stage_metrics[s]["percentage"]
            bar = "#" * int(pct * 40)
            print(f"  {s:15} | {pct:6.1%} | {bar}")
        print("="*105 + "\n")
        
        summary_data["per_stage_execution_metrics"] = per_stage_metrics
        
    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary_data, handle, indent=2)
    print(f"Summary JSON saved to {summary_path}")


def train_learned_predictor(
    stages: list[BaseStage],
    validation_examples: tuple[QAExample, ...],
) -> Callable[[Query], int]:
    from sklearn.tree import DecisionTreeClassifier
    import numpy as np
    from src.eval.runner import _query, _prediction_correct
    from src.router.cascade import extract_query_features
    
    X_train = []
    y_train = []
    
    for ex in validation_examples:
        query = _query(ex)
        X_train.append(extract_query_features(query))
        
        optimal_idx = 4
        for idx in range(5):
            stage_ans = stages[idx].generate(query)
            if _prediction_correct(stage_ans, ex):
                optimal_idx = idx
                break
        y_train.append(optimal_idx)
        
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    
    # Train Decision Tree with depth 5 and custom manual weights to prevent collapsing
    clf = DecisionTreeClassifier(max_depth=5, class_weight={0: 1.0, 1: 1.0, 2: 2.0, 3: 2.0, 4: 2.0}, random_state=42)
    clf.fit(X_train, y_train)
    
    print(f"Learned routing classifier trained on {len(validation_examples)} examples. Fit accuracy: {clf.score(X_train, y_train):.2%}")
    
    importances = clf.feature_importances_
    feature_names = [
        "char_len", "word_len", "lexical_complexity", "reasoning_kw_count",
        "math_expr_count", "code_syntax_count", "entity_density", "est_reasoning_depth", "retrieval_complexity",
        "domain_general", "domain_code", "domain_math", "domain_physics", "domain_reasoning", "domain_retrieval"
    ]
    indices = np.argsort(importances)[::-1]
    print("Top 3 learned routing features:")
    for i in range(min(3, len(indices))):
        idx = indices[i]
        print(f"  - {feature_names[idx]}: {importances[idx]:.4f}")
        
    def predict_fn(query: Query) -> int:
        features = extract_query_features(query)
        return int(clf.predict([features])[0])
        
    return predict_fn


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results", help="Directory for CSV/JSON outputs.")
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], help="Seed list.")
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_mixed_difficulty_benchmark()
    validation_examples, evaluation_examples = split_mixed_difficulty_benchmark(dataset, validation_fraction=0.40, seed=0)
    
    print(f"Total benchmark questions: {len(dataset.examples)}")
    print(f"Validation examples: {len(validation_examples)}, Evaluation examples: {len(evaluation_examples)}")
    
    # Perform threshold tuning on seed 0 pipeline with learned predictor
    base_pipeline = build_canonical_pipeline(seed=0)
    predictor = train_learned_predictor(base_pipeline.router._stages, validation_examples)
    base_pipeline.router._predictor = predictor
    tuned_thresholds = tune_cascade_thresholds(base_pipeline.router, validation_examples)
    
    eval_dataset = type(dataset)(name=dataset.name, description=dataset.description, examples=evaluation_examples)
    factories = build_router_factories(validation_examples, tuned_thresholds, predictor)
    
    run = evaluate_suite(eval_dataset, factories, args.seeds)

    write_records_csv(run.records, output_dir / "records.csv")
    write_aggregates_json(run.aggregates, output_dir / "aggregates.json")
    write_pareto_json(run.pareto_energy, output_dir / "pareto_energy.json")
    write_pareto_json(run.pareto_latency, output_dir / "pareto_latency.json")
    
    _write_execution_trace(run, output_dir)
    _report_ablation_and_statistics(run, output_dir, tuned_thresholds)
    
    plot_pareto_curves(run, figures_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
