from __future__ import annotations

import copy

import pytest

from src.config import load_config, validate_config
from src.pipeline import build_canonical_pipeline
from src.verifier.learned import LearnedVerifier
from src.verifier.rule_based import RuleBasedVerifier


class TestConfigValidation:
    def test_load_config_returns_validated_config(self):
        config = load_config("configs/default.yaml")
        assert config["measurement"]["methodology"] == "flops_estimate"
        assert config["thresholds"]["tau_0"] == pytest.approx(0.90)

    def test_invalid_threshold_rejected(self):
        config = load_config("configs/default.yaml")
        broken = copy.deepcopy(config)
        broken["thresholds"]["tau_0"] = 1.5
        with pytest.raises(ValueError, match="thresholds.tau_0"):
            validate_config(broken)

    def test_invalid_measurement_method_rejected(self):
        config = load_config("configs/default.yaml")
        broken = copy.deepcopy(config)
        broken["measurement"]["methodology"] = "hardware_profiler"
        with pytest.raises(ValueError, match="measurement.methodology"):
            validate_config(broken)


class TestLearnedVerifier:
    def test_learned_verifier_is_calibrated(self):
        learned = LearnedVerifier.from_teacher(RuleBasedVerifier())
        summary = learned.calibration_summary
        assert summary.n_examples >= 4
        assert 0.0 <= summary.mean_teacher_score <= 1.0
        assert 0.0 <= summary.mean_learned_score <= 1.0
        assert summary.rmse >= 0.0

    def test_canonical_pipeline_uses_learned_verifier(self):
        pipeline = build_canonical_pipeline()
        assert isinstance(pipeline.verifier, LearnedVerifier)
        assert pipeline.verifier.calibration_summary.n_examples >= 4
