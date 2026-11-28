"""
The command-line options shared by the evaluation runners (evaluations/post_fine_tuning_evaluations/code/runners/:
run_single_prompt, run_multi_prompt, run_distance_interference, run_extrapolation). Each runner adds them to its own
parser, then adds its own options.
What differs between the runners is passed in: the default --out file, the default datasets, the options it requires
and the help texts it words differently.
"""

import argparse
from typing import Dict, Optional, Sequence

# Help texts of the shared options; a runner may replace any of them (None = no help text).
HELP: Dict[str, Optional[str]] = {
    "root": "folder prepared by download_datasets.py",
    "max-images": "a random sample of N images per dataset",
    "max-minutes": "stop cleanly after this time (exit code 3): the same command resumes where it stopped",
    "stt-weights": "STT-B .pth for our models (downloaded if omitted)",
    "ours-short-side": "our models only: bring every image to this length of its short side (the training scale, "
                       "1500 for SA-1B) before the model; masks come back to the native size. Default: native",
    "table": "print the table of the records in --out and exit",
}


def add_runner_options(
    parser: argparse.ArgumentParser,
    out: str,
    datasets: Optional[Sequence[str]] = None,
    root: bool = True,
    short_side: bool = False,
    table: bool = False,
    required: Sequence[str] = (),
    help: Optional[Dict[str, Optional[str]]] = None,
) -> None:
    """
    Adds --root (unless `root` is False), --out (default `out`), --models, --datasets (only when `datasets` is given:
    its default), --device, --max-images, --seed, --max-minutes, --stt-weights, then --ours-short-side and --table when
    asked. `required`: the names of the options the runner requires (they get no default). `help`: help texts that
    replace those of HELP.
    """
    texts = {**HELP, **(help or {})}

    def add(name: str, **kwargs) -> None:
        if name in required:
            kwargs.pop("default", None)
            kwargs["required"] = True
        parser.add_argument("--" + name, help=texts.get(name), **kwargs)

    if root:
        add("root")
    add("out", default=out)
    add("models", nargs="+", default=[])
    if datasets is not None:
        add("datasets", nargs="+", default=list(datasets))
    add("device", default="cuda")
    add("max-images", type=int, default=None)
    add("seed", type=int, default=0)
    add("max-minutes", type=float, default=None)
    add("stt-weights", default=None)
    if short_side:
        add("ours-short-side", type=int, default=None)
    if table:
        add("table", action="store_true")
