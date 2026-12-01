# src

Shared tools of the project: code used by more than one of its parts (training, evaluation, notebooks), in the
package `stt_tools`.

| Module | What it is | Used by |
|---|---|---|
| `stt_tools/options.py` | `Option` (one command-line option as data) and `make_parser(options, ...)`, which builds an argparse parser from a list of them | `training/code/train.py` (`TRAIN_OPTIONS`), the evaluation runners (`OPTIONS`) |
| `stt_tools/runner_options.py` | the options shared by the evaluation runners (`SHARED`, `out_option`, `datasets_option`) | `evaluations/post_fine_tuning_evaluations/code/runners/` |
| `stt_tools/dataset_loaders.py` | the loaders of the evaluation datasets (`load_dataset`, `subsample`, `sa1b_items`, `Item`, one loader per dataset) | the evaluation runners, `utilities/make_timberseg_example.py`, the results notebook |
| `stt_tools/image_loop.py` | `evaluate_images`: the loop over the images with every model of the run inside it, so that each image is loaded and prepared (center points, pairs) once for all the models; `TimeLimit` | `run_single_prompt.py`, `run_multi_prompt.py`, `run_distance_interference.py` |
| `stt_tools/cache.py` | what is reused instead of recomputed and with which key: `model_key` and `check_records` (the runners' records are keyed by alias + weights + short side), `Replay` (the validation steps of a training, `--cache-validation`) | the evaluation runners, `training/code/train.py` |

Each part lists its own options and passes the list to `make_parser`:

```python
from stt_tools.options import Option, make_parser

OPTIONS = [
    Option("out", required=True),
    Option("lr-new", 1e-3),                       # a float: the type comes from the default (write 1.0, never 1)
    Option("no-amp", flag=True),                  # an on/off switch
    SHARED["seed"].but(help="its own wording"),   # a shared option, reworded
]
args = make_parser(OPTIONS, description=__doc__).parse_args(argv)
```

New shared tools go here as modules of `stt_tools`.

**What is reused, and where.** Only what gives the same result bit for bit (inference caching audit, chapters 4 and 7):
the decoded image and its center points for all the models of a run (`image_loop`); the rescaled, padded and pooled
image for all the calls on one image (`ImageSession` in `evaluations/post_fine_tuning_evaluations/code/wrappers/ours_wrapper.py`,
built on `Foveator.prepare_image`); the records of a runner, when resuming (`cache.check_records`); the validation steps
of a training (`cache.Replay`, opt-in). Nothing is cached inside the model or the Foveator.

**Importing it.** Nothing needs installing: the code that uses `stt_tools` puts this folder on `sys.path` in one
place per part (`training/__init__.py`, and `runners/__init__.py` and `utilities/__init__.py` for the evaluation
code), so a fresh clone runs
with the usual commands, here and on the HPC. When the project gets a `pyproject.toml`, `pip install -e .` will make
`stt_tools` importable everywhere and those lines can go.
