"""
The loop of the evaluation runners: over the datasets and their images, with every model of the run inside it. Each
image is loaded once and prepared once (center points, order of the segments, pairs: what does not depend on the
model) for all the models, instead of once per model.

    models = [(name, model), ...]                  # all loaded before the loop
    evaluate_images(models, all_items, out_path, records, prepare, evaluate, deadline)

- prepare(dataset, image_name, image, masks) -> data: once per image;
- evaluate(model, data) -> [record]: once per model; the loop adds to every record the model's name ("model") and its
  `cache.model_key` (weights, short side).

The records are appended to `out_path`, one JSON line each, and the file is flushed after every image. A run that
stops is resumed where it stopped: a model skips the images that already have its records in `records` (read from
`out_path` by the runner, with its own `read_records`). TimeLimit is raised between two images once `deadline`
(a time.time() value) has passed.
"""

import json
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .cache import check_records, model_key


class TimeLimit(Exception):
    """Raised between two images when --max-minutes has passed: everything written so far is kept."""


def evaluate_images(
    models: Sequence[Tuple[str, object]],
    all_items: Dict[str, list],
    out_path: str,
    records: List[dict],
    prepare: Callable,
    evaluate: Callable,
    deadline: Optional[float] = None,
    log_every: int = 50,
) -> None:
    keys = {name: model_key(model) for name, model in models}
    for name, key in keys.items():
        check_records(records, name, key)
    done = {(r["model"], r["dataset"], r["image"]) for r in records}
    names = ", ".join(name for name, _ in models)
    with open(out_path, "a", encoding="utf8", newline="\n") as out:
        for dataset, items in all_items.items():
            print(f"{dataset}: {len(items)} images, models {names}", flush=True)
            started = time.time()
            for i, item in enumerate(items):
                todo = [(name, model) for name, model in models if (name, dataset, item.name) not in done]
                if not todo:
                    continue
                if deadline is not None and time.time() > deadline:
                    raise TimeLimit
                image, masks = item.load()
                data = prepare(dataset, item.name, image, masks)
                for name, model in todo:
                    rows = evaluate(model, data)
                    out.write("".join(json.dumps({"model": name, **r, **keys[name]}) + "\n" for r in rows))
                out.flush()
                if (i + 1) % log_every == 0:
                    print(f"  {dataset}: {i + 1}/{len(items)} images, {time.time() - started:.0f}s", flush=True)
