"""
Checks that the Python environment has the versions of the reference environment (account A of the
cluster, see `cluster/requisiti.txt`). Used by `prepara_ambiente.sh`:

    python -m segment_those_things.training.env_check

Exit code 0 if the main libraries match, 1 otherwise (with the list of the differences).
"""

import sys
from importlib import metadata
from typing import Dict, List

EXPECTED = {
    "torch": "2.14.1+cu126",
    "numpy": "2.4.6",
    "pillow": "13.0.0",
    "matplotlib": "3.11.2",
    "pytest": "9.2.0",
}
EXPECTED_PYTHON = "3.11"


def installed_versions(names) -> Dict[str, str]:
    found = {}
    for name in names:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = "non installato"
    return found


def differences(expected: Dict[str, str], found: Dict[str, str]) -> List[str]:
    return [
        f"{name}: trovato {found.get(name, 'non installato')}, atteso {version}"
        for name, version in expected.items()
        if found.get(name) != version
    ]


def main() -> int:
    found = installed_versions(EXPECTED)
    problems = differences(EXPECTED, found)
    python = f"{sys.version_info.major}.{sys.version_info.minor}"
    if python != EXPECTED_PYTHON:
        problems.append(f"python: trovato {python}, atteso {EXPECTED_PYTHON}")
    for name in EXPECTED:
        print(f"  {name} {found[name]}")
    if problems:
        print("ATTENZIONE: l'ambiente differisce da quello di riferimento:")
        for line in problems:
            print("  -", line)
        return 1
    print("VERSIONI OK: l'ambiente coincide con quello di riferimento.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
