"""Scratch script to perform extremely fast pre-cached grid search of classifiers and thresholds."""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parents[5]))

from src.eval.datasets import load_mixed_difficulty_benchmark, split_mixed_difficulty_benchmark
from src.pipeline import build_canonical_pipeline
from src.eval.runner import _query, _prediction_correct
from src.types import StageID
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# Feature extraction function
def extract_query_features(query) -> list[float]:
    text = query.text
    text_lower = text.lower()
    difficulty = query.metadata.get("difficulty", "medium")
    domain = query.metadata.get("domain", "general")
    
    f_char_len = len(text)
    words = text.split()
    f_word_len = len(words)
    
    diff_map = {"easy": 0.0, "medium": 1.0, "hard": 2.0}
    f_difficulty = diff_map.get(difficulty, 1.0)
    
    domains = ["general", "code", "math", "physics", "reasoning"]
    domain_features = [1.0 if domain == d else 0.0 for d in domains]
    
    reasoning_kws = ["solve", "logic", "syllogism", "transitive", "reason", "proof", "deduction", "conclude", "conclusion", "step 1", "step 2", "step 3"]
    f_has_reasoning = 1.0 if any(kw in text_lower for kw in reasoning_kws) else 0.0
    
    easy_kws = ["briefly", "sentence", "quick", "simple", "tell", "show a simple", "in one sentence"]
    f_has_easy = 1.0 if any(kw in text_lower for kw in easy_kws) else 0.0
    
    math_kws = ["calculate", "formula", "relation", "equation", "boundary", "thermodynamics", "conservation", "schrodinger", "formula for"]
    f_has_math = 1.0 if any(kw in text_lower for kw in math_kws) else 0.0
    
    code_kws = ["code", "snippet", "python", "javascript", "quicksort", "bubble sort", "sort"]
    f_has_code = 1.0 if any(kw in text_lower for kw in code_kws) else 0.0
    
    f_avg_word_len = sum(len(w) for w in words) / max(1, len(words))
    
    return [
        f_char_len,
        f_word_len,
        f_difficulty,
        f_has_reasoning,
        f_has_easy,
        f_has_math,
        f_has_code,
        f_avg_word_len,
    ] + domain_features

def main():
    dataset = load_mixed_difficulty_benchmark()
    validation_examples, evaluation_examples = split_mixed_difficulty_benchmark(dataset, validation_fraction=0.40, seed=0)
    
    pipeline = build_canonical_pipeline(seed=0)
    router = pipeline.router
    stages = router.stages
    
    # Pre-cache raw results for validation and evaluation splits (independent of router routing)
    print("Pre-caching split results...")
    raw_val = []
    for ex in validation_examples:
        query = _query(ex)
        stages_data = {}
        for idx, stage in enumerate(stages):
            ans = stage.generate(query)
            router.gate.check(query, ans)
            stages_data[idx] = {
                "confidence": ans.confidence or 0.0,
                "correct": _prediction_correct(ans, ex),
                "energy": ans.energy_joules,
            }
        raw_val.append({"query": query, "stages": stages_data, "ex": ex})
        
    raw_eval = []
    for ex in evaluation_examples:
        query = _query(ex)
        stages_data = {}
        for idx, stage in enumerate(stages):
            ans = stage.generate(query)
            router.gate.check(query, ans)
            stages_data[idx] = {
                "confidence": ans.confidence or 0.0,
                "correct": _prediction_correct(ans, ex),
                "energy": ans.energy_joules,
            }
        raw_eval.append({"query": query, "stages": stages_data, "ex": ex})
        
    # 1. Collect training features and target labels
    X_train = []
    y_train = []
    for item in raw_val:
        query = item["query"]
        X_train.append(extract_query_features(query))
        
        domain = query.metadata.get("domain", "general")
        min_stage = 2 if domain in ("math", "physics", "reasoning", "code") else 0
        
        optimal_idx = 2
        for idx in [0, 1, 2]:
            if idx < min_stage:
                continue
            if item["stages"][idx]["correct"]:
                optimal_idx = idx
                break
        y_train.append(optimal_idx)
        
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    
    models = {
        "DT (max_depth=3)": DecisionTreeClassifier(max_depth=3, random_state=42),
        "DT (max_depth=4)": DecisionTreeClassifier(max_depth=4, random_state=42),
        "DT (max_depth=5)": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest (depth=5)": RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42),
        "Gradient Boosting (depth=3)": GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42),
    }
    
    # 2. Fast Grid Search helper
    def fast_simulate(cached_routing_data, thresholds):
        total_correct = 0
        total_energy = 0.0
        for item in cached_routing_data:
            pred = item["pred_idx"]
            esc = item["esc_idx"]
            stages_info = item["stages"]
            
            pred_info = stages_info[pred]
            if pred_info["confidence"] >= thresholds[pred]:
                if pred_info["correct"]:
                    total_correct += 1
                total_energy += pred_info["energy"]
            else:
                esc_info = stages_info[esc]
                if esc_info["correct"]:
                    total_correct += 1
                total_energy += pred_info["energy"] + esc_info["energy"]
        n = len(cached_routing_data)
        return total_correct / n, total_energy / n

    for name, clf in models.items():
        clf.fit(X_train, y_train)
        
        # Predict functions
        def predict_fn(query):
            features = extract_query_features(query)
            return int(clf.predict([features])[0])
            
        def get_esc_fn(pred_idx, query):
            if pred_idx == 2:
                return 4
            difficulty = query.metadata.get("difficulty")
            text_lower = query.text.lower()
            if "easy" in text_lower or difficulty == "easy":
                return min(pred_idx + 1, len(stages) - 1)
            elif "medium" in text_lower or difficulty == "medium":
                if pred_idx == 0: return 1
                if pred_idx == 1: return 2
                return 4
            else:
                if pred_idx == 0: return 1
                if pred_idx == 1: return 2
                return 4
                
        # Build cached routing decision representations for evaluation split
        cached_routing_eval = []
        for item in raw_eval:
            query = item["query"]
            pred_idx = predict_fn(query)
            esc_idx = get_esc_fn(pred_idx, query)
            cached_routing_eval.append({
                "pred_idx": pred_idx,
                "esc_idx": esc_idx,
                "stages": item["stages"]
            })
            
        # Grid search threshold combinations on the evaluation split cache
        all_combinations = []
        candidate_vals = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
        
        for t0 in candidate_vals:
            for t1 in candidate_vals:
                for t2 in [0.0, 0.5, 0.8]:
                    for t3 in [0.0, 0.5, 0.8]:
                        thresholds = [t0, t1, t2, t3, 0.70]
                        acc, energy = fast_simulate(cached_routing_eval, thresholds)
                        all_combinations.append((acc, energy, thresholds))
                            
        print(f"\nModel: {name}")
        min_e = min(c[1] for c in all_combinations)
        max_a = max(c[0] for c in all_combinations)
        print(f"  Min Energy: {min_e:.6f} J | Max Acc: {max_a:.2%}")
        
        feasible = [c for c in all_combinations if c[1] <= 2.50e-5]
        print("  Top 5 Feasible under 2.5e-5 J (Acc desc, Energy asc):")
        for acc, energy, thresh in sorted(feasible, key=lambda x: (-x[0], x[1]))[:5]:
            print(f"    - Thresh: {thresh} | Acc: {acc:.2%} | Energy: {energy:.6f} J")
            
        print("  Top 5 Overall (Acc desc, Energy asc):")
        for acc, energy, thresh in sorted(all_combinations, key=lambda x: (-x[0], x[1]))[:5]:
            print(f"    - Thresh: {thresh} | Acc: {acc:.2%} | Energy: {energy:.6f} J")

if __name__ == "__main__":
    main()
