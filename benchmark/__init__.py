"""AUBO Bench v1. Simulation only. Import from the repository root."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, str(ROOT / "llm"))
VERSION = "1.0.0"
