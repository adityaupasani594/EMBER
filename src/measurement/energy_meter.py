"""Latency and energy metering for real LLM stage execution.

Supports:
1. True Apple Silicon hardware power sampling via ``powermetrics`` when running
   with root privileges on macOS (``sudo``).
2. Measured wall-clock / inference duration multiplied by a configurable power
   profile when running unprivileged (explicitly tagged as
   ``duration_power_profile`` in the measurement metadata).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Callable, TypeVar

T = TypeVar("T")

_COMBINED_POWER_RE = re.compile(
    r"Combined Power \(CPU \+ GPU \+ ANE\):\s*([\d.]+)\s*mW"
)
_CPU_POWER_RE = re.compile(r"CPU Power:\s*([\d.]+)\s*mW")
_GPU_POWER_RE = re.compile(r"GPU Power:\s*([\d.]+)\s*mW")


@dataclass(frozen=True)
class EnergyMeasurement:
    """Measured latency and energy for a single stage invocation."""

    energy_joules: float
    latency_ms: float
    power_watts: float
    source: str


def _parse_powermetrics_watts(stdout: str) -> float | None:
    """Extract mean package power in Watts from ``powermetrics`` text output."""
    combined = [float(m) for m in _COMBINED_POWER_RE.findall(stdout)]
    if combined:
        return (sum(combined) / len(combined)) / 1000.0

    cpu = [float(m) for m in _CPU_POWER_RE.findall(stdout)]
    gpu = [float(m) for m in _GPU_POWER_RE.findall(stdout)]
    if cpu or gpu:
        mean_cpu = (sum(cpu) / len(cpu)) if cpu else 0.0
        mean_gpu = (sum(gpu) / len(gpu)) if gpu else 0.0
        return (mean_cpu + mean_gpu) / 1000.0

    return None


class EnergyMeter:
    """Measures wall-clock latency and energy consumption for a callable."""

    def __init__(
        self,
        *,
        default_power_watts: float = 15.0,
        use_powermetrics: bool = True,
        sample_interval_ms: int = 100,
    ) -> None:
        if default_power_watts <= 0:
            raise ValueError("default_power_watts must be positive.")
        self.default_power_watts = default_power_watts
        self.use_powermetrics = use_powermetrics
        self.sample_interval_ms = sample_interval_ms

    def _can_use_powermetrics(self) -> bool:
        return (
            self.use_powermetrics
            and sys.platform == "darwin"
            and hasattr(os, "geteuid")
            and os.geteuid() == 0
        )

    def measure(self, fn: Callable[[], T]) -> tuple[T, EnergyMeasurement]:
        """Execute ``fn()`` and return ``(result, EnergyMeasurement)``."""
        proc: subprocess.Popen[str] | None = None
        if self._can_use_powermetrics():
            proc = subprocess.Popen(
                [
                    "powermetrics",
                    "--samplers",
                    "cpu_power,gpu_power",
                    "-i",
                    str(self.sample_interval_ms),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )

        start = time.perf_counter()
        try:
            result = fn()
        finally:
            elapsed_s = max(1e-6, time.perf_counter() - start)
            power_watts: float | None = None
            if proc is not None:
                proc.terminate()
                try:
                    stdout, _ = proc.communicate(timeout=2.0)
                    power_watts = _parse_powermetrics_watts(stdout)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.communicate()

        if power_watts is not None and power_watts > 0:
            source = "powermetrics"
        else:
            power_watts = self.default_power_watts
            source = "duration_power_profile"

        return result, EnergyMeasurement(
            energy_joules=power_watts * elapsed_s,
            latency_ms=elapsed_s * 1000.0,
            power_watts=power_watts,
            source=source,
        )


__all__ = ["EnergyMeasurement", "EnergyMeter"]
