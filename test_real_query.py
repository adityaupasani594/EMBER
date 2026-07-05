import torch
import torch.nn as nn
import numpy as np

# =====================================================================
# VEDANT'S VERIFIED ARCHITECTURE
# =====================================================================
class Stage3PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 30),
            nn.Tanh(),
            nn.Linear(30, 1)
        )
    def forward(self, x):
        return self.net(x)

"""Legacy query demo wrapper wired to the canonical pipeline."""

from __future__ import annotations

from src.pipeline import run_demo_query


if __name__ == "__main__":
    result = run_demo_query("What is the capital of France?")
    print(result)
