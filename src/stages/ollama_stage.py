"""Ollama-backed cascade stage for real local LLM inference."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from src.measurement.energy_meter import EnergyMeter
from src.stages.base import BaseStage
from src.types import Answer, Query, StageID


class OllamaStage(BaseStage):
    """A cascade tier backed by a real local model served via Ollama."""

    def __init__(
        self,
        stage_id: StageID,
        model: str,
        *,
        base_url: str = "http://127.0.0.1:11434",
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout_seconds: float = 120.0,
        energy_meter: EnergyMeter | None = None,
    ) -> None:
        self._stage_id = stage_id
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.energy_meter = energy_meter or EnergyMeter()

    @property
    def stage_id(self) -> StageID:
        return self._stage_id

    def _call_ollama(self, prompt: str, *, max_tokens: int | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": max_tokens if max_tokens is not None else self.max_tokens,
            },
        }
        if self.system_prompt:
            payload["system"] = self.system_prompt

        req = urllib.request.Request(
            url=f"{self.base_url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise ConnectionError(
                f"Failed to reach Ollama at {self.base_url} for model '{self.model}'. "
                "Ensure 'ollama serve' is running and the model is pulled."
            ) from exc

    def generate(self, query: Query) -> Answer:
        max_tokens = query.metadata.get("max_tokens")
        override = int(max_tokens) if isinstance(max_tokens, int) and max_tokens > 0 else None
        raw, measurement = self.energy_meter.measure(
            lambda: self._call_ollama(query.text, max_tokens=override)
        )
        text = str(raw.get("response", "")).strip()
        # Prefer Ollama's server-side total_duration if present, else wall-clock.
        total_ns = raw.get("total_duration")
        latency_ms = (
            float(total_ns) / 1_000_000.0
            if isinstance(total_ns, (int, float)) and total_ns > 0
            else measurement.latency_ms
        )
        energy_joules = (
            measurement.energy_joules
            if measurement.source == "powermetrics"
            else measurement.power_watts * (latency_ms / 1000.0)
        )
        return Answer(
            text=text or "[empty response]",
            stage=self._stage_id,
            energy_joules=energy_joules,
            latency_ms=latency_ms,
        )

    def __repr__(self) -> str:
        return f"OllamaStage(stage={self._stage_id.name}, model={self.model!r})"


__all__ = ["OllamaStage"]
