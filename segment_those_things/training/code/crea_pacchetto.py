"""
Builds `sttcode.tar.gz` in the workspace root: the code to copy on the cluster (segment_those_things
and external/STT), with the shell scripts converted to Unix line endings (a Windows CRLF in a
.sh / .sbatch breaks bash on the cluster). Run it on the PC from the workspace root:

    python segment_those_things/training/code/crea_pacchetto.py
"""

import io
import os
import tarfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
INCLUDE = ["segment_those_things", os.path.join("external", "STT")]
# results: the records of the evaluation stay on the PC; pre_fine_tuning_evaluations: 29 MB of notebook and tables the cluster never reads
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".git", ".ipynb_checkpoints", "results", "pre_fine_tuning_evaluations"}
SKIP_SUFFIXES = (".ipynb",)
UNIX_TEXT = (".sh", ".sbatch")


def build(out_path: str) -> int:
    count = 0
    with tarfile.open(out_path, "w:gz") as tar:
        for top in INCLUDE:
            for folder, dirs, files in os.walk(os.path.join(ROOT, top)):
                dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
                for name in sorted(files):
                    if name.endswith(SKIP_SUFFIXES):
                        continue
                    path = os.path.join(folder, name)
                    arcname = os.path.relpath(path, ROOT).replace(os.sep, "/")
                    if name.endswith(UNIX_TEXT):
                        with open(path, "rb") as f:
                            data = f.read().replace(b"\r\n", b"\n")
                        info = tarfile.TarInfo(arcname)
                        info.size = len(data)
                        info.mode = 0o755
                        info.mtime = int(time.time())
                        tar.addfile(info, io.BytesIO(data))
                    else:
                        tar.add(path, arcname=arcname)
                    count += 1
    return count


if __name__ == "__main__":
    out = os.path.join(ROOT, "sttcode.tar.gz")
    n = build(out)
    print(f"{out}: {n} file, {os.path.getsize(out) / 2**20:.1f} MB")
