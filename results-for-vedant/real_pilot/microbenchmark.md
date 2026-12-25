# Micro-Benchmark Results (n=20 GSM8K + MMLU queries)

## 1. Feature Extraction Overhead
| Method | Mean Latency (ms) | Median Latency (ms) | Mean Energy (J) | Median Energy (J) |
|---|---:|---:|---:|---:|
| Surface Features (`15-dim`) | 0.3261 | 0.2485 | 0.004892 | 0.003728 |
| Semantic Embedding (`nomic-embed-text:latest`, `768-dim`) | 122.11 | 109.68 | 1.8317 | 1.6452 |

## 2. Verification Overhead
| Method | Mean Latency (ms) | Median Latency (ms) | Mean Energy (J) | Median Energy (J) |
|---|---:|---:|---:|---:|
| `LearnedVerifier` (`7-dim` linear) | 0.2567 | 0.1761 | 0.003850 | 0.002642 |
| LLM-as-a-Judge (`mistral:latest`) | 1148.71 | 1344.61 | 17.2307 | 20.1692 |
