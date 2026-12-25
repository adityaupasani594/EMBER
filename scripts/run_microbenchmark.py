"""Micro-benchmark measuring per-query latency and energy overhead for:
1. Surface features (`extract_query_features`, 15-dim) vs. Semantic embeddings (`nomic-embed-text:latest`, 768-dim)
2. Lightweight linear verifier (`LearnedVerifier`, 7-dim) vs. LLM-as-a-Judge (Ollama)

Records results to `results-for-vedant/real_pilot/microbenchmark.json` and `microbenchmark.md`.

Usage:
    python scripts/run_microbenchmark.py
    python scripts/run_microbenchmark.py --n-queries 20 --judge-model qwen2.5:3b
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from statistics import mean, median

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.real_benchmarks import load_benchmark_suite
from src.measurement.energy_meter import EnergyMeter
from src.router.cascade import extract_query_features
from src.stages.ollama_stage import OllamaStage
from src.types import Answer, Query, StageID
from src.verifier.learned import LearnedVerifier
from src.verifier.rule_based import RuleBasedVerifier


def _list_ollama_models(base_url: str) -> list[str]:
    url = base_url.rstrip("/") + "/api/tags"
    with urllib.request.urlopen(url, timeout=5.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [m["name"] for m in data.get("models", [])]


def _pick_model(available: list[str], preferred: str, fallbacks: list[str]) -> str:
    if preferred in available:
        return preferred
    for fb in fallbacks:
        if fb in available:
            return fb
    raise RuntimeError(f"None of {[preferred] + fallbacks} found in Ollama models: {available}")


def _embed_ollama(text: str, model: str, base_url: str) -> list[float]:
    payload = json.dumps({"model": model, "input": text}).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/api/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    embeddings = data.get("embeddings") or []
    return embeddings[0] if embeddings else data.get("embedding", [])


def _summarize(latencies_ms: list[float], energies_j: list[float]) -> dict:
    return {
        "n": len(latencies_ms),
        "mean_latency_ms": mean(latencies_ms),
        "median_latency_ms": median(latencies_ms),
        "min_latency_ms": min(latencies_ms),
        "max_latency_ms": max(latencies_ms),
        "mean_energy_joules": mean(energies_j),
        "median_energy_joules": median(energies_j),
        "min_energy_joules": min(energies_j),
        "max_energy_joules": max(energies_j),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-queries", type=int, default=20, help="Total queries (half GSM8K, half MMLU).")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:11434", help="Ollama base URL.")
    parser.add_argument("--embed-model", type=str, default="nomic-embed-text:latest", help="Embedding model.")
    parser.add_argument("--judge-model", type=str, default="qwen2.5:3b", help="LLM-as-a-judge model.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results-for-vedant/real_pilot",
        help="Directory to write microbenchmark.json and microbenchmark.md.",
    )
    args = parser.parse_args(argv)

    available = _list_ollama_models(args.base_url)
    embed_model = _pick_model(available, args.embed_model, ["nomic-embed-text"])
    judge_model = _pick_model(
        available,
        args.judge_model,
        ["qwen2.5:3b", "qwen2.5:7b", "mistral:latest", "llama3.1:8b", "qwen3:8b"],
    )
    print(f"Using embed_model={embed_model}, judge_model={judge_model}")

    per_bench = max(1, args.n_queries // 2)
    examples = load_benchmark_suite(("gsm8k", "mmlu"), limit_per_benchmark=per_bench)[: args.n_queries]
    queries = [Query(text=ex.prompt, query_id=ex.query_id) for ex in examples]
    print(f"Loaded {len(queries)} queries ({per_bench} GSM8K + {len(queries) - per_bench} MMLU).")

    meter = EnergyMeter(default_power_watts=15.0, use_powermetrics=True, sample_interval_ms=100)
    verifier = LearnedVerifier.from_teacher(RuleBasedVerifier())
    judge_stage = OllamaStage(
        stage_id=StageID.KNOWLEDGE,
        model=judge_model,
        base_url=args.base_url,
        temperature=0.0,
        max_tokens=64,
        timeout_seconds=120.0,
        energy_meter=meter,
    )

    # Warm up Ollama models once so cold-start model loading does not skew per-query latency
    print("Warming up embedding and judge models...")
    _ = _embed_ollama("warmup", embed_model, args.base_url)
    _ = judge_stage.generate(Query(text="Reply with 1.0.", metadata={"max_tokens": 8}))

    # 1. Surface features (15-dim)
    surf_lat, surf_eng = [], []
    for q in queries:
        _, m = meter.measure(lambda q=q: extract_query_features(q))
        surf_lat.append(m.latency_ms)
        surf_eng.append(m.energy_joules)

    # 2. Semantic embeddings (768-dim)
    emb_lat, emb_eng = [], []
    emb_dim = 0
    for i, q in enumerate(queries, 1):
        vec, m = meter.measure(lambda q=q: _embed_ollama(q.text, embed_model, args.base_url))
        emb_dim = len(vec)
        emb_lat.append(m.latency_ms)
        emb_eng.append(m.energy_joules)
        print(f"  [embed {i}/{len(queries)}] {m.latency_ms:.1f} ms, {m.energy_joules:.3f} J (dim={emb_dim})")

    # 3. LearnedVerifier (7-dim linear)
    dummy_answers = [
        Answer(text="The final answer is 42.", stage=StageID.KNOWLEDGE, confidence=0.8)
        for _ in queries
    ]
    ver_lat, ver_eng = [], []
    for q, a in zip(queries, dummy_answers):
        _, m = meter.measure(lambda q=q, a=a: verifier.score(q, a))
        ver_lat.append(m.latency_ms)
        ver_eng.append(m.energy_joules)

    # 4. LLM-as-a-Judge
    judge_lat, judge_eng = [], []
    for i, (q, a) in enumerate(zip(queries, dummy_answers), 1):
        judge_prompt = (
            "You are a strict grading judge. Given the question and candidate answer, "
            "output a single correctness score between 0.0 and 1.0 and one brief reason.\n\n"
            f"Question: {q.text}\nCandidate Answer: {a.text}\nScore:"
        )
        ans = judge_stage.generate(Query(text=judge_prompt, metadata={"max_tokens": 64}))
        judge_lat.append(ans.latency_ms)
        judge_eng.append(ans.energy_joules)
        print(f"  [judge {i}/{len(queries)}] {ans.latency_ms:.1f} ms, {ans.energy_joules:.3f} J")

    results = {
        "n_queries": len(queries),
        "embed_model": embed_model,
        "embed_dim": emb_dim,
        "judge_model": judge_model,
        "feature_extraction": {
            "surface_15d": _summarize(surf_lat, surf_eng),
            "semantic_embedding": _summarize(emb_lat, emb_eng),
        },
        "verification": {
            "learned_linear_verifier": _summarize(ver_lat, ver_eng),
            "llm_as_a_judge": _summarize(judge_lat, judge_eng),
        },
    }

    out_dir = REPO_ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "microbenchmark.json"
    md_path = out_dir / "microbenchmark.md"

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    s_sum = results["feature_extraction"]["surface_15d"]
    e_sum = results["feature_extraction"]["semantic_embedding"]
    v_sum = results["verification"]["learned_linear_verifier"]
    j_sum = results["verification"]["llm_as_a_judge"]

    md_lines = [
        f"# Micro-Benchmark Results (n={len(queries)} GSM8K + MMLU queries)",
        "",
        "## 1. Feature Extraction Overhead",
        "| Method | Mean Latency (ms) | Median Latency (ms) | Mean Energy (J) | Median Energy (J) |",
        "|---|---:|---:|---:|---:|",
        f"| Surface Features (`15-dim`) | {s_sum['mean_latency_ms']:.4f} | {s_sum['median_latency_ms']:.4f} | {s_sum['mean_energy_joules']:.6f} | {s_sum['median_energy_joules']:.6f} |",
        f"| Semantic Embedding (`{embed_model}`, `{emb_dim}-dim`) | {e_sum['mean_latency_ms']:.2f} | {e_sum['median_latency_ms']:.2f} | {e_sum['mean_energy_joules']:.4f} | {e_sum['median_energy_joules']:.4f} |",
        "",
        "## 2. Verification Overhead",
        "| Method | Mean Latency (ms) | Median Latency (ms) | Mean Energy (J) | Median Energy (J) |",
        "|---|---:|---:|---:|---:|",
        f"| `LearnedVerifier` (`7-dim` linear) | {v_sum['mean_latency_ms']:.4f} | {v_sum['median_latency_ms']:.4f} | {v_sum['mean_energy_joules']:.6f} | {v_sum['median_energy_joules']:.6f} |",
        f"| LLM-as-a-Judge (`{judge_model}`) | {j_sum['mean_latency_ms']:.2f} | {j_sum['median_latency_ms']:.2f} | {j_sum['mean_energy_joules']:.4f} | {j_sum['median_energy_joules']:.4f} |",
        "",
    ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    print("\n" + "\n".join(md_lines))
    print(f"Saved JSON to {json_path}")
    print(f"Saved Markdown to {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
