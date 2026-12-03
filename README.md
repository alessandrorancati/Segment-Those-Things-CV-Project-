# Segment Those Things

**What this is.** A Computer Vision project by Alessandro Rancati, Luca Siano and Giordana Lo Cascio. It extends
[Segment This Thing](https://github.com/facebookresearch/segment_this_thing) (STT), a promptable segmentation model
by Meta, from one point prompt to many. We took both the encoder and the decoder from STT, with small adjustments.

**License.** [CC BY-NC 4.0](LICENSE), like STT: non-commercial use only. Meta does not endorse this project.

**The idea.** STT tokenizes a 1280 x 1280 crop around its single prompt with a fixed foveated pattern of 172 tokens,
so segmenting K objects of one image takes K encoder passes. We tokenize the whole image once, with quadtrees
conditioned on all the K prompts: patches are fine near each prompt and coarser away from them, and rho sets the radius
of each fovea relative to the longest side of the image. One encoder pass then answers every prompt.

Two variants were fine-tuned from STT-B, with rho = 0.2 and 150 000 steps of up to 16 prompts per image:
- **v1** decodes all the prompts together on one shared context;
- **v2** decodes each prompt in its own pass.

**Report.** For a complete presentation of the work (the tokenization, the two decoders, the data, the fine-tuning,
the evaluation and its results, the limitations), read the report
[`Segment_Those_Things_report.pdf`](Segment_Those_Things_report.pdf).

**Learn more.** The notebooks are saved with their outputs, so they can be read on GitHub without running anything.
- To learn more about **the evaluation**, see
  [`post_fine_tuning_evaluations.ipynb`](evaluations/post_fine_tuning_evaluations/post_fine_tuning_evaluations.ipynb)
  (the comparison with STT, SAM, MobileSAM and EfficientSAM: mask quality with one and several prompts, computational
  cost, extrapolation to 100 prompts, object size, interference between prompts) and
  [the README of the evaluation](evaluations/post_fine_tuning_evaluations/results/README.md) (how to run the notebook
  and the evaluations again).
- To learn more about **rho**, see [`rho_results.ipynb`](training/rho_analysis/rho_results.ipynb) (how rho was chosen,
  the training curves and the diagnostics of the two variants).
- To learn more about **the tokenization**, see [`experiments.ipynb`](experiments/experiments.ipynb) (how it was
  designed, step by step, and how it compares with STT's).

## Data

No dataset is stored in the repository; it holds only the evaluation records and the small files the notebooks read.

| Data | What it contains | Used for |
|---|---|---|
| [SA-1B](https://ai.meta.com/datasets/segment-anything-downloads/) (Meta), shards `sa_000000` and `sa_000001` | high-resolution everyday images, about 100 masks each, made by the data engine of SAM | fine-tuning (the first 500 images are the validation set); the token counts before it |
| SA-1B, shard `sa_000002` | the same, never seen in training | extrapolation up to 100 prompts |
| NDD20, TimberSeg, EgoHOS, ZeroWaste-f | dolphin fins, timber logs, hands and objects seen in first person, waste on a sorting line | evaluation with one prompt per object |
| LVIS (on COCO images), NDISPark, BBBC038, TimberSeg | everyday objects, parked vehicles, cell nuclei, timber logs: many objects per image | evaluation with several prompts per image |

The evaluation datasets are downloaded by a script; their licenses are listed at the top of it. Run it from
`evaluations/post_fine_tuning_evaluations/code/`, with `EVAL_DATA` the folder that will hold them (about 12 GB):

```bash
python -m utilities.download_datasets --root EVAL_DATA --minimal --delete-archives
```

The SA-1B shards come from Meta's page, under Meta's own license. They are gzip-compressed although named `.tar`, and
the code needs them uncompressed: decompress each one once, in place.

```bash
python -c "import gzip, os, shutil, sys; t = sys.argv[1]; f = gzip.open(t); g = open(t + '.tmp', 'wb'); shutil.copyfileobj(f, g, 1 << 24); f.close(); g.close(); os.replace(t + '.tmp', t)" sa_000000.tar
```

## Setup

Python 3.11 or later. The commands work as written on Linux, macOS and Windows, from the root of the repository.

```bash
git clone https://github.com/alessandrorancati/Segment-Those-Things-CV-Project-.git
cd Segment-Those-Things-CV-Project-
python -m venv .venv
```

Activate the environment (`source .venv/bin/activate` on Linux and macOS, `.venv\Scripts\activate` on Windows). Then
install everything: the model, training, the evaluation with its baselines, and Jupyter.

```bash
python -m pip install -r requirements.txt
```

On Windows, for a GPU, first install the CUDA build of torch. On macOS everything runs on the CPU. For both, and for
the exact cluster environment, see [`requirements/README.md`](requirements/README.md).

**Weights.** Download `v1_step_150000.pt` and `v2_step_150000.pt` (about 357 MB each) from the
[release](https://github.com/alessandrorancati/Segment-Those-Things-CV-Project-/releases). Put them in `weights/v1/` and
`weights/v2/`, next to the `config.json` files. The STT-B weights and those of the baselines are downloaded
automatically the first time they are needed.

**Data.** None is needed to use the models or to read the notebooks. To train or to run the evaluations again, see
[Data](#data).

## Usage

**Segment an image.** The first command opens a window: a left click adds a prompt, a right click clears them. The
second gives the prompts as `x,y` pixels and saves the figure:

```bash
python segment_those_things/demo.py --input experiments/img1.png --weights weights/v2/v2_step_150000.pt
python segment_those_things/demo.py --input experiments/img1.png --weights weights/v2/v2_step_150000.pt --prompts 420,640 697,480 1165,1010 --save out.png
```

**In Python**, from `evaluations/post_fine_tuning_evaluations/code/`:

```python
import numpy as np
from PIL import Image
from wrappers.ours_wrapper import load_ours

model = load_ours("../../../weights/v2", "v2_step_150000.pt")              # GPU if available, else CPU
image = np.array(Image.open("../../../experiments/img1.png").convert("RGB"))
masks = model.predict_joint(image, [(420, 640), (697, 480), (1165, 1010)])  # one pass, one (H, W) bool mask per point
```

**Notebooks.** For further information related to our results you can check the following notebook

| Notebook | Shows |
|---|---|
| [`experiments/experiments.ipynb`](experiments/experiments.ipynb) | how the tokenization was designed, compared with STT's |
| [`training/rho_analysis/rho_results.ipynb`](training/rho_analysis/rho_results.ipynb) | the choice of rho and the training of the two variants |
| [`evaluations/post_fine_tuning_evaluations/post_fine_tuning_evaluations.ipynb`](evaluations/post_fine_tuning_evaluations/post_fine_tuning_evaluations.ipynb) | the comparison with the baselines: quality, cost, extrapolation to 100 prompts |

**Evaluations.** Run them from `evaluations/post_fine_tuning_evaluations/code/`, on a GPU, once the datasets are in
`EVAL_DATA` (see [Data](#data)). For example:

```bash
python -m runners.run_single_prompt --root EVAL_DATA --out single.jsonl --models stt-b sam-b ours:../../../weights/v2@v2_step_150000.pt=ours-v2
```

[`results/README.md`](evaluations/post_fine_tuning_evaluations/results/README.md) gives the command of every
evaluation (single prompt, multi-prompt, distance between prompts, cost, extrapolation).

**Training.** Run on a GPU, with the STT-B weights as a file:

```bash
python -c "import torch; torch.hub.download_url_to_file('https://huggingface.co/facebook/segment_this_thing/resolve/main/stt-b-qbkbmb5qsb4q2.pth', 'stt_b.pth')"
python -m training.code.train --out runs/v1 --tars sa_000000.tar sa_000001.tar --stt-weights stt_b.pth --rho 0.2 --unfrozen-blocks 12 --unfreeze-decoder --steps 150000 --max-prompts 16 --eval-every 250 --ckpt-every 500 --workers 5 --max-minutes 1380
```

- **v1** is the command above, with the settings of `weights/v1/config.json`.
- **v2** adds `--shared-mlp-position --prompt-as-token --per-prompt-decoding --budget 100000 --keep-every 25000`.
- **Resuming:** `--max-minutes` stops the run cleanly, and launching the same command again resumes it from
  `runs/v1/last.pt`.
- **Outputs:** `runs/v1/` gets `config.json`, `metrics.jsonl`, `last.pt` and `best.pt`.
- **Using the result:** `--weights runs/v1/best.pt` in the demo.

## Repository

| Path | Contents |
|---|---|
| [`Segment_Those_Things_report.pdf`](Segment_Those_Things_report.pdf) | the report: a presentation of the whole work |
| [`segment_those_things/`](segment_those_things) | the model, the multi-foveal tokenization (`Foveator`), the predictor, the demo |
| [`training/`](training) | the fine-tuning (`code/`) and the analysis of rho (`rho_analysis/`) |
| [`evaluations/`](evaluations) | the token counts before fine-tuning, and the evaluation of the models after it |
| [`experiments/`](experiments) | the design of the tokenization |
| [`src/stt_tools/`](src) | tools shared by training and evaluation |
| [`weights/`](weights), [`requirements/`](requirements) | the configurations of the two models, the libraries |
