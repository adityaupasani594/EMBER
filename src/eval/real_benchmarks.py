"""Standard benchmark loaders and graders (GSM8K, MMLU) for real-LLM pilots."""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class RealBenchmarkExample:
    """A single example from a standard external benchmark."""

    query_id: str
    benchmark: str
    subject: str
    question: str
    gold_answer: str
    prompt: str


def _fetch_hf_rows(dataset: str, config: str, split: str, limit: int) -> list[dict]:
    """Fetch up to ``limit`` rows from HuggingFace datasets-server REST API."""
    rows: list[dict] = []
    offset = 0
    while len(rows) < limit:
        batch = min(100, limit - len(rows))
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config={config}&split={split}"
            f"&offset={offset}&length={batch}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "EMBER-Benchmark/0.1"})
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        batch_rows = payload.get("rows", [])
        if not batch_rows:
            break
        for item in batch_rows:
            rows.append(item["row"])
        offset += len(batch_rows)
    return rows[:limit]


def _load_or_cache_jsonl(
    cache_path: Path,
    fetcher: callable,
) -> list[dict]:
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
    rows = fetcher()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return rows


def extract_gsm8k_number(text: str) -> str | None:
    """Extract final numeric answer from GSM8K gold or model output."""
    if not text:
        return None
    hash_match = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", text)
    if hash_match:
        return hash_match.group(1).replace(",", "").strip()
    boxed_match = re.search(r"\\boxed\{([-+]?[\d,]+(?:\.\d+)?)\}", text)
    if boxed_match:
        return boxed_match.group(1).replace(",", "").strip()
    numbers = re.findall(r"[-+]?[\d,]+(?:\.\d+)?", text)
    if numbers:
        return numbers[-1].replace(",", "").strip()
    return None


def grade_gsm8k(prediction: str, gold_answer: str) -> bool:
    """Return True if extracted numeric answers match."""
    pred_num = extract_gsm8k_number(prediction)
    gold_num = extract_gsm8k_number(gold_answer)
    if pred_num is None or gold_num is None:
        return False
    try:
        return abs(float(pred_num) - float(gold_num)) < 1e-6
    except ValueError:
        return pred_num == gold_num


def extract_mmlu_choice(text: str) -> str | None:
    """Extract multiple-choice letter A/B/C/D from model output."""
    if not text:
        return None
    patterns = [
        r"(?:final\s+answer|answer)\s*(?:is|:)?\s*\(?([A-D])\)?\b",
        r"\\boxed\{([A-D])\}",
        r"^\s*\(?([A-D])\)?[\.\):]?\s*$",
        r"\b([A-D])\b",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
        if matches:
            return matches[-1].upper()
    return None


def grade_mmlu(prediction: str, gold_letter: str) -> bool:
    """Return True if extracted choice letter matches gold_letter (A-D)."""
    pred = extract_mmlu_choice(prediction)
    return pred is not None and pred == gold_letter.strip().upper()


def grade_example(example: RealBenchmarkExample, prediction: str) -> bool:
    """Dispatch grading by benchmark name."""
    if example.benchmark == "gsm8k":
        return grade_gsm8k(prediction, example.gold_answer)
    if example.benchmark == "mmlu":
        return grade_mmlu(prediction, example.gold_answer)
    raise ValueError(f"Unsupported benchmark: {example.benchmark}")


def load_gsm8k(
    limit: int = 100,
    *,
    split: str = "test",
    cache_dir: str | Path = "data/benchmarks",
) -> list[RealBenchmarkExample]:
    """Load up to ``limit`` GSM8K examples (cached locally)."""
    cache_path = Path(cache_dir) / f"gsm8k_{split}_{limit}.jsonl"
    rows = _load_or_cache_jsonl(
        cache_path,
        lambda: _fetch_hf_rows("openai%2Fgsm8k", "main", split, limit),
    )
    examples: list[RealBenchmarkExample] = []
    for idx, row in enumerate(rows[:limit]):
        question = str(row["question"]).strip()
        answer = str(row["answer"]).strip()
        gold = extract_gsm8k_number(answer) or answer
        prompt = (
            "Solve the following math problem step by step. "
            "End your response with '#### <number>'.\n\n"
            f"Question: {question}"
        )
        examples.append(
            RealBenchmarkExample(
                query_id=f"gsm8k_{idx:04d}",
                benchmark="gsm8k",
                subject="math",
                question=question,
                gold_answer=gold,
                prompt=prompt,
            )
        )
    return examples


def load_mmlu(
    limit: int = 100,
    *,
    split: str = "test",
    cache_dir: str | Path = "data/benchmarks",
) -> list[RealBenchmarkExample]:
    """Load up to ``limit`` MMLU examples (cached locally)."""
    cache_path = Path(cache_dir) / f"mmlu_{split}_{limit}.jsonl"
    rows = _load_or_cache_jsonl(
        cache_path,
        lambda: _fetch_hf_rows("cais%2Fmmlu", "all", split, limit),
    )
    letters = ("A", "B", "C", "D")
    examples: list[RealBenchmarkExample] = []
    for idx, row in enumerate(rows[:limit]):
        question = str(row["question"]).strip()
        choices = [str(c).strip() for c in row["choices"]]
        gold_idx = int(row["answer"])
        gold_letter = letters[gold_idx]
        subject = str(row.get("subject", "general"))
        choices_block = "\n".join(
            f"{letters[i]}. {choices[i]}" for i in range(min(4, len(choices)))
        )
        prompt = (
            "Answer the following multiple-choice question. "
            "Respond ONLY with 'Answer: <LETTER>' (A, B, C, or D) and nothing else.\n\n"
            f"Question: {question}\n{choices_block}"
        )
        examples.append(
            RealBenchmarkExample(
                query_id=f"mmlu_{idx:04d}",
                benchmark="mmlu",
                subject=subject,
                question=question,
                gold_answer=gold_letter,
                prompt=prompt,
            )
        )
    return examples


def load_benchmark_suite(
    benchmarks: Iterable[str] = ("gsm8k", "mmlu"),
    *,
    limit_per_benchmark: int = 100,
    cache_dir: str | Path = "data/benchmarks",
) -> list[RealBenchmarkExample]:
    """Load and concatenate requested standard benchmarks."""
    all_examples: list[RealBenchmarkExample] = []
    for name in benchmarks:
        key = name.strip().lower()
        if key == "gsm8k":
            all_examples.extend(load_gsm8k(limit_per_benchmark, cache_dir=cache_dir))
        elif key == "mmlu":
            all_examples.extend(load_mmlu(limit_per_benchmark, cache_dir=cache_dir))
        else:
            raise ValueError(f"Unknown benchmark '{name}'. Supported: gsm8k, mmlu.")
    return all_examples


__all__ = [
    "RealBenchmarkExample",
    "extract_gsm8k_number",
    "extract_mmlu_choice",
    "grade_example",
    "grade_gsm8k",
    "grade_mmlu",
    "load_benchmark_suite",
    "load_gsm8k",
    "load_mmlu",
]
