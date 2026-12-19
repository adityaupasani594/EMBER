"""Unit tests for OllamaStage, EnergyMeter, and GSM8K/MMLU benchmark graders."""

from __future__ import annotations

import json
from io import BytesIO
from unittest.mock import patch

import pytest
import yaml

from scripts.run_real_pilot import _build_ollama_stages, _build_routers
from src.eval.real_benchmarks import (
    RealBenchmarkExample,
    extract_gsm8k_number,
    extract_mmlu_choice,
    grade_example,
    grade_gsm8k,
    grade_mmlu,
)
from src.measurement.energy_meter import EnergyMeter, _parse_powermetrics_watts
from src.stages.ollama_stage import OllamaStage
from src.types import Query, StageID


def test_parse_powermetrics_watts_combined() -> None:
    sample = "Combined Power (CPU + GPU + ANE): 12450 mW\nCombined Power (CPU + GPU + ANE): 13550 mW\n"
    watts = _parse_powermetrics_watts(sample)
    assert watts == pytest.approx(13.0)


def test_energy_meter_duration_profile() -> None:
    meter = EnergyMeter(default_power_watts=10.0, use_powermetrics=False)
    res, measurement = meter.measure(lambda: 42)
    assert res == 42
    assert measurement.source == "duration_power_profile"
    assert measurement.latency_ms > 0.0
    assert measurement.energy_joules > 0.0


def test_ollama_stage_generate_mocked() -> None:
    fake_payload = {
        "response": "#### 42",
        "total_duration": 250_000_000,  # 250 ms
    }

    class _FakeResp:
        def __init__(self, body: bytes) -> None:
            self._buf = BytesIO(body)

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    meter = EnergyMeter(default_power_watts=12.0, use_powermetrics=False)
    stage = OllamaStage(StageID.REFLEX, "qwen2.5:0.5b", energy_meter=meter)
    with patch("urllib.request.urlopen", return_value=_FakeResp(json.dumps(fake_payload).encode())):
        ans = stage.generate(Query(text="What is 6 * 7?"))

    assert ans.stage == StageID.REFLEX
    assert ans.text == "#### 42"
    assert ans.latency_ms == pytest.approx(250.0)
    assert ans.energy_joules == pytest.approx(3.0)


def test_gsm8k_grading() -> None:
    assert extract_gsm8k_number("Step 1... #### 1,234") == "1234"
    assert extract_gsm8k_number("The answer is \\boxed{42}.") == "42"
    assert grade_gsm8k("Work... #### 42", "42")
    assert not grade_gsm8k("Work... #### 41", "42")


def test_mmlu_grading() -> None:
    assert extract_mmlu_choice("Answer: C") == "C"
    assert extract_mmlu_choice("Therefore \\boxed{B}") == "B"
    assert grade_mmlu("I think Answer: d.", "D")
    assert not grade_mmlu("Answer: A", "D")

    ex = RealBenchmarkExample(
        query_id="mmlu_0",
        benchmark="mmlu",
        subject="physics",
        question="q",
        gold_answer="B",
        prompt="p",
    )
    assert grade_example(ex, "Answer: B")


def test_ollama_pilot_config_builds_stages() -> None:
    with open("configs/ollama_pilot.yaml", "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    stages = _build_ollama_stages(cfg)
    assert [s.stage_id for s in stages] == [
        StageID.REFLEX,
        StageID.KNOWLEDGE,
        StageID.REASONING,
    ]
    routers = _build_routers(cfg)
    assert set(routers.keys()) == {"always_largest", "fixed_threshold", "cascade"}
    for factory in routers.values():
        factory()
