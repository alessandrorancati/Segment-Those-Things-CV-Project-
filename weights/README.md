# Weights of the two variants

The checkpoints (about 357 MB each) are too large for the repository. They are attached to a release:
https://github.com/alessandrorancati/Segment-Those-Things-CV-Project-/releases

Download them and put each one, with the same name, next to its `config.json`:

| Release file | Put it in | Variant |
|---|---|---|
| `v1_step_150000.pt` | `weights/v1/` | v1 |
| `v2_step_150000.pt` | `weights/v2/` | v2 |

A checkpoint contains only the weights that were trained. The other ones are those of STT-B, which the code downloads
from the authors' repository on HuggingFace the first time they are needed.

## License

The weights were obtained by fine-tuning those of [Segment This Thing](https://github.com/facebookresearch/segment_this_thing)
(STT, Copyright (c) Meta Platforms, Inc. and affiliates, CC BY-NC 4.0) on a part of SA-1B. They are released under
CC BY-NC 4.0, like the rest of this project (see [`LICENSE`](../LICENSE)). Meta does not endorse this project.
