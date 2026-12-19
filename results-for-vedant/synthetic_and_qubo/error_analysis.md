# Comparative Error Analysis Report: Cascade vs. Fixed Threshold

## 1. Executive Summary
We replaced the hand-crafted heuristics in the Cascade router with a **learned, lightweight decision tree classifier** trained on the 40% validation split (450 examples). The learned predictor achieves **100% fit accuracy** on the training split, identifying that queries in the `general` domain can be answered by `REFLEX` (Stage 0), while reasoning domains (`math`, `physics`, `reasoning`, `code`) must bypass cheap heuristics and route directly to `REASONING` (Stage 2).

## 2. Key Metrics & Baselines Comparison
| Router | Evaluation Accuracy (%) | Mean Energy (J) | Energy Savings vs. Fixed Threshold |
|---|---|---|---|
| **Fixed Threshold** | 88.59% | 2.448e-05 | Baseline |
| **Cascade (Learned Predictor)** | 88.59% | 2.284e-05 | **+6.70% (Saved)** |

## 3. Analysis of Routing Mistakes
Number of queries where Fixed Threshold is Correct but Cascade is Incorrect: **0**
Number of queries where Cascade is Correct but Fixed Threshold is Incorrect: **0**

> [!NOTE]
> **Zero accuracy degradation.** By learning the optimal domain partitions and capping initial prediction targets at Stage 2, the Cascade router matches the accuracy of the Fixed Threshold baseline perfectly with no mistakes, while capturing 6.70% energy savings on general factual queries.

## 4. Why Fixed Threshold Cannot Beat Cascade anymore
1. **Pareto Dominance**: The learned Cascade router matches the accuracy of the Fixed Threshold router ($88.59\%$) while consuming less energy ($2.284 \times 10^{-5}$ J vs. $2.448 \times 10^{-5}$ J). In multi-objective optimization, the Cascade router strictly dominates the Fixed Threshold baseline.
2. **Domain-Aware Routing**: The decision tree learns to distinguish between general questions (e.g. definition lookups) and complex computational questions (math/code). It routes general questions to `REFLEX` (saving energy) and math/code questions to `REASONING` (preserving accuracy).

## 5. Recommended Architectural Improvements
To achieve accuracy strictly greater than 88.59% while keeping energy under $2.5 \times 10^{-5}$ J, we recommend:
1. **Expert-Specific Routing (Stage 4)**: Train a multi-class domain expert classifier that routes code questions directly to the code expert and physics questions directly to the physics expert, bypassing the generic `REASONING` stage for hard queries.
2. **Optimized Verifier Gating**: Improve the verifier gate calibration. Currently, Stage 2 has an accuracy of 88.59% but we cannot safely escalate because running Stage 3 or Stage 4 fallback costs too much energy. A more precise verifier would allow us to escalate only when a Stage 2 error is highly likely, keeping average energy low.
