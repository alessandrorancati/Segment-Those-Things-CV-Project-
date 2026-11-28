"""Fine-tuning of the model: data, targets, loss, training loop and diagnostics.
The model itself and its inference (`model.py`, `predictor.py`, `demo.py`) do not depend on this
folder (it imports the model from `segment_those_things`); the evaluation code reuses parts of it."""

import sys
from pathlib import Path

# The shared tools of the project (src/stt_tools) are importable from all the training code, with no install:
# src/ is next to this folder, at the root of the repository.
_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)