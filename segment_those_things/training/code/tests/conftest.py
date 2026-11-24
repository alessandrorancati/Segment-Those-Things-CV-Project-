import sys
from pathlib import Path

# On some Anaconda/Windows setups importing torch before numpy aborts the process with
# "OMP: Error #15" (two copies of the OpenMP runtime). Importing numpy first avoids it.
import numpy  # noqa: F401

# Make `segment_those_things` importable when pytest is not started from the workspace root.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
