"""
The options shared by the evaluation runners (evaluations/post_fine_tuning_evaluations/code/runners/:
run_single_prompt, run_multi_prompt, run_distance_interference, run_extrapolation). Each runner lists the ones it
takes in its own OPTIONS, in its own order, and changes what it words differently with `.but(...)`, for example
`SHARED["seed"].but(help="seed of the order of the segments")`.
"""

from typing import Sequence

from .options import Option

SHARED = {
    option.name: option
    for option in (
        Option("root", help="folder prepared by download_datasets.py"),
        Option("models", default=[], nargs="+"),
        Option("device", default="cuda"),
        Option("max-images", type=int, help="a random sample of N images per dataset"),
        Option("seed", default=0),
        Option("max-minutes", type=float,
               help="stop cleanly after this time (exit code 3): the same command resumes where it stopped"),
        Option("stt-weights", help="STT-B .pth for our models (downloaded if omitted)"),
        Option("ours-short-side", type=int,
               help="our models only: bring every image to this length of its short side (the training scale, "
                    "1500 for SA-1B) before the model; masks come back to the native size. Default: native"),
        Option("table", flag=True, help="print the table of the records in --out and exit"),
    )
}


def out_option(default: str) -> Option:
    """--out: the records file of a runner, `default` if not given."""
    return Option("out", default=default)


def datasets_option(default: Sequence[str]) -> Option:
    """--datasets: the datasets of a runner, `default` if not given."""
    return Option("datasets", default=list(default), nargs="+")
