# src

Shared tools of the project: code used by more than one of its parts (training, evaluation, notebooks), in the
package `stt_tools`.

| Module | What it is | Used by |
|---|---|---|
| `stt_tools/runner_options.py` | the command-line options shared by the evaluation runners | `evaluations/post_fine_tuning_evaluations/code/runners/` |

New shared tools go here as modules of `stt_tools`; the cache, when it is added, will be `stt_tools/cache.py`.

**Importing it.** Nothing needs installing: the code that uses `stt_tools` puts this folder on `sys.path` in one
place (for the evaluation runners, `runners/__init__.py`), so a fresh clone runs with the usual commands, here and on
the HPC. When the project gets a `pyproject.toml`, `pip install -e .` will make `stt_tools` importable everywhere and
that line can go.
