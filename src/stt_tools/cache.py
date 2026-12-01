"""
What the project reuses instead of computing it again, and the keys that say when a result may be reused. Only what
gives the same result bit for bit is reused (see the inference caching audit, chapters 4 and 7):

- decoded image and center points, for all the models of a run, one image at a time:
  `stt_tools.image_loop.evaluate_images`;
- rescaled image, float padded image and pooling pyramid, for all the calls on one image: `ImageSession`
  (evaluations/post_fine_tuning_evaluations/code/wrappers/ours_wrapper.py), built on `Foveator.prepare_image`;
- result records, when a runner resumes, keyed by alias + `model_key` + dataset + image: `model_key`,
  `check_records` below;
- validation steps, for one training run (train.py --cache-validation): `Replay` below.

Nothing is cached inside the model or the Foveator, and nothing the model produces during training: the weights
change at every step.
"""

import copy
from typing import Iterable, List, Optional

# The part of the key of a runner's records that the alias of the model does not carry.
KEY_FIELDS = ("weights", "short_side")


def model_key(model) -> dict:
    """
    {"weights": ..., "short_side": ...} of a loaded model: what identifies its weights (OursWrapper.weights, the start
    of the sha256 of the checkpoint; None for the baselines, whose weights are pinned by URL in the code) and the
    short side its images are brought to (None: native resolution).
    """
    return {field: getattr(model, field, None) for field in KEY_FIELDS}


def check_records(records: List[dict], name: str, key: dict) -> None:
    """
    Stops the run if the records of `name` already in the output file were made with another key: an alias that now
    points to another checkpoint or another scale would otherwise keep its old results, because a runner skips the
    images that the alias has already done. Records written before the key was recorded have neither field: they are
    taken as made with this model, as before, and a warning says so.
    """
    mine = [r for r in records if r.get("model") == name]
    keyed = [r for r in mine if all(field in r for field in KEY_FIELDS)]
    others = {tuple(r[field] for field in KEY_FIELDS) for r in keyed} - {tuple(key[field] for field in KEY_FIELDS)}
    if others:
        found = dict(zip(KEY_FIELDS, next(iter(others))))
        raise SystemExit(
            f"{name}: the records already in the output file were made with {found}, not with {key}. "
            "Write to another --out or give the model another alias."
        )
    if len(keyed) < len(mine):
        print(f"{name}: {len(mine) - len(keyed)} records of the output file do not say which weights they were made "
              "with (written before that was recorded): they are taken as made with this model", flush=True)


class Replay:
    """
    An iterable whose items are produced once. The first complete pass iterates `iterable` and keeps a deep copy of
    every item; the later passes yield the kept copies without iterating it again. The copy keeps the items in this
    process's own memory: tensors received from DataLoader workers live in shared memory, one file descriptor each.
    A pass that stops early keeps nothing, so the next pass starts again from `iterable`.

    Only for inputs that are the same at every pass, such as the fixed validation steps of the training
    (train.py --cache-validation). The items must not be modified by whoever iterates.
    """

    def __init__(self, iterable: Iterable):
        self.iterable = iterable
        self.items: Optional[list] = None

    def __iter__(self):
        if self.items is not None:
            yield from self.items
            return
        items = []
        for item in self.iterable:
            items.append(copy.deepcopy(item))
            yield items[-1]
        self.items = items
