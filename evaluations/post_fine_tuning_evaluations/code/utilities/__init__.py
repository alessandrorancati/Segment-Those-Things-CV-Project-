import sys
from pathlib import Path

# The shared tools of the project (src/stt_tools, for example the dataset loaders) are importable from every
# utility, with no install: src/ is four folders up from here, at the root of the repository.
_SRC = str(Path(__file__).resolve().parents[4] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
