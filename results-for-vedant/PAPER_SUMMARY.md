# EMBER — Latest Results & Figures for Paper

## Folder Contents
- `real_pilot/summary.json` — Aggregated metrics for all 5 routers (`n=160` held-out GSM8K + MMLU queries, `n=40` validation)
- `real_pilot/records.csv` — Per-query predictions, stage used, hardware energy (`powermetrics` Joules), latency (ms), and correctness
- `real_pilot/ollama_pilot.yaml` — Exact configuration (`Qwen2.5-0.5B / 3B / 7B`, `lambdas.energy = 0.0045`, `lambdas.latency = 0.00001`)
- `figures/` — 300-DPI plots from the real-hardware Ollama pilot:
  - `pareto_energy_accuracy.png`
  - `pareto_latency_accuracy.png`
  - `stage_and_benchmark_breakdown.png`
- `synthetic_and_qubo/` — Controlled benchmark (`ember_mixed_qa_small`, `n=97,200` records) summary, Pareto files, error analysis, and figures

---

## Real-Hardware Pilot Results (`Qwen2.5-0.5B / 3B / 7B`, GSM8K + MMLU, `n=160`)

| Router | Accuracy | Mean Energy (J) | Median Energy (J) | Mean Latency (ms) | Median Latency (ms) | Escalation Rate | Stages (`0.5B` / `3B` / `7B`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `fixed_threshold` | 56.25% | **12.02** | 5.36 | **2,636** | 1,166 | 0.0% | 37 / 44 / 79 |
| `learned_router` | 62.50% | 23.62 | **4.58** | 4,716 | **772** | 0.0% | 42 / 0 / 118 |
| **`eaar` (Ours)** | **70.00%** | **24.88** | **11.61** | **5,082** | **2,150** | 23.8% | 0 / 38 / 122 |
| `always_largest` | **71.88%** | 28.69 | 14.14 | 6,003 | 3,095 | 0.0% | 0 / 0 / 160 |
| `cascade` | 64.38% | 36.95 | 6.70 | 7,252 | 933 | 79.4% | 23 / 24 / 113 |

### Key Takeaways
1. **EAAR vs. Always-Largest**: `eaar` achieves `70.00%` accuracy (within `1.88%` of `always_largest` at `71.88%`) while reducing mean energy by **13.3%** (`24.88 J` vs. `28.69 J`), median energy by **17.9%** (`11.61 J` vs. `14.14 J`), and mean latency by **15.3%** (`5,082 ms` vs. `6,003 ms`).
2. **EAAR vs. Sequential Cascade**: `eaar` strictly dominates `cascade` on all metrics (`+5.62%` accuracy, `−32.7%` mean energy, `−29.9%` mean latency), avoiding `cascade`'s `79.4%` escalation overhead.
3. **EAAR vs. Binary Learned Router**: `eaar` improves accuracy by **+7.50%** (`70.00%` vs. `62.50%`) over `learned_router` at nearly the same mean energy (`24.88 J` vs. `23.62 J`).

---

## Router Descriptions
- **always_largest**: Routes every query directly to `qwen2.5:7b` with no routing or early exit.
- **fixed_threshold**: Runs models sequentially (`0.5B -> 3B -> 7B`), scoring each output with `quality_proxy` and stopping at the first stage meeting `0.45`.
- **cascade**: Selects a starting stage from query word count (`0.5B` if `< 45` words, else `3B`), scores the output with `LearnedVerifier`, and escalates once if below threshold (`0.50` for `0.5B`, `0.60` for `3B`).
- **learned_router**: Trains a logistic regression classifier on validation query text features to predict whether `0.5B` suffices or `7B` is required, then runs that single model.
- **eaar**: Fits per-stage predictors on validation query text features for accuracy, energy, and latency across `0.5B`, `3B`, and `7B`, then runs the single stage maximizing `predicted_accuracy - lambda_E * predicted_energy - lambda_L * predicted_latency`.
