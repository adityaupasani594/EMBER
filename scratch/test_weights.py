"""Scratch script to simulate different stage classifiers and weights for budget constraint."""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parents[5]))

import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from src.eval.datasets import load_mixed_difficulty_benchmark, split_mixed_difficulty_benchmark
from src.eval.runner import _query, _prediction_correct
from src.router.cascade import extract_query_features
from scripts.run_eval import simulate_cascade

def main():
    dataset = load_mixed_difficulty_benchmark()
    validation_examples, evaluation_examples = split_mixed_difficulty_benchmark(dataset, validation_fraction=0.40, seed=0)
    
    from src.pipeline import build_canonical_pipeline
    stages = build_canonical_pipeline(seed=0).stages
    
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
    
    X_val = []
    y_val = []
    for ex in evaluation_examples:
        query = _query(ex)
        X_val.append(extract_query_features(query))
        optimal_idx = 4
        for idx in range(5):
            stage_ans = stages[idx].generate(query)
            if _prediction_correct(stage_ans, ex):
                optimal_idx = idx
                break
        y_val.append(optimal_idx)
    X_val = np.array(X_val)
    y_val = np.array(y_val)

    costs = [5.0e-6, 1.2e-5, 2.4e-5, 8.95e-4, 4.73e-5]
    
    print("Class label counts in train:", np.bincount(y_train))
    print("Class label counts in val:", np.bincount(y_val))
    
    # Print sample queries for each class
    for label in range(5):
        indices = np.where(y_train == label)[0]
        print(f"\nClass {label} sample queries (total={len(indices)}):")
        for idx in indices[:5]:
            print(f"  - {validation_examples[idx].question} | Fact: {validation_examples[idx].gold_answer}")
    
    print("\nGrid searching manual weights for DT (max_depth=5):")
    best_dt = None
    best_dt_acc = 0.0
    best_dt_energy = 999.0
    best_dt_weights = None
    
    # Grid search weights for classes 2, 3, 4
    for w2 in [1.0, 2.0, 3.0]:
        for w3 in [1.0, 1.5, 2.0, 2.5, 3.0]:
            for w4 in [1.0, 2.0, 3.0]:
                weights = {0: 1.0, 1: 1.0, 2: w2, 3: w3, 4: w4}
                clf = DecisionTreeClassifier(max_depth=5, class_weight=weights, random_state=42)
                clf.fit(X_train, y_train)
                preds = clf.predict(X_val)
                
                pred_counts = np.bincount(preds, minlength=5)
                mean_energy = sum(pred_counts[i] * costs[i] for i in range(5)) / len(preds)
                acc = sum(1 for i in range(len(preds)) if preds[i] >= y_val[i]) / len(preds)
                
                if mean_energy <= 2.45e-5:
                    # Check if all 5 stages have utilization >= 1%
                    pcts = [pred_counts[i]/len(preds) for i in range(5)]
                    if all(pct >= 0.01 for pct in pcts):
                        if acc > best_dt_acc or (abs(acc - best_dt_acc) < 1e-9 and mean_energy < best_dt_energy):
                            best_dt_acc = acc
                            best_dt_energy = mean_energy
                            best_dt_weights = weights
                            best_dt = pcts
                            
    if best_dt_weights:
        print(f"Best DT Weights: {best_dt_weights} | Acc: {best_dt_acc:.2%} | Energy: {best_dt_energy:.6e} J | Utilization: {[f'{p:.1%}' for p in best_dt]}")
    else:
        print("No DT weights found satisfying budget & utilization constraints.")
        
    print("\nGrid searching manual weights for RF (n=10, depth=5):")
    best_rf = None
    best_rf_acc = 0.0
    best_rf_energy = 999.0
    best_rf_weights = None
    
    for w2 in [1.0, 2.0, 3.0]:
        for w3 in [1.0, 1.5, 2.0, 2.5, 3.0]:
            for w4 in [1.0, 2.0, 3.0]:
                weights = {0: 1.0, 1: 1.0, 2: w2, 3: w3, 4: w4}
                clf = RandomForestClassifier(n_estimators=10, max_depth=5, class_weight=weights, random_state=42)
                clf.fit(X_train, y_train)
                preds = clf.predict(X_val)
                
                pred_counts = np.bincount(preds, minlength=5)
                mean_energy = sum(pred_counts[i] * costs[i] for i in range(5)) / len(preds)
                acc = sum(1 for i in range(len(preds)) if preds[i] >= y_val[i]) / len(preds)
                
                if mean_energy <= 2.45e-5:
                    pcts = [pred_counts[i]/len(preds) for i in range(5)]
                    if all(pct >= 0.01 for pct in pcts):
                        if acc > best_rf_acc or (abs(acc - best_rf_acc) < 1e-9 and mean_energy < best_rf_energy):
                            best_rf_acc = acc
                            best_rf_energy = mean_energy
                            best_rf_weights = weights
                            best_rf = pcts
                            
    if best_rf_weights:
        print(f"Best RF Weights: {best_rf_weights} | Acc: {best_rf_acc:.2%} | Energy: {best_rf_energy:.6e} J | Utilization: {[f'{p:.1%}' for p in best_rf]}")
    else:
        print("No RF weights found satisfying budget & utilization constraints.")

if __name__ == "__main__":
    main()
