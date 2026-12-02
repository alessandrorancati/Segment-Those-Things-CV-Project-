# Evaluation results

The notebook [`post_fine_tuning_evaluations.ipynb`](../post_fine_tuning_evaluations.ipynb) reads the raw records of the
evaluation runs. They are shipped compressed in `results.tar.gz`, in this folder (about 47 MB, about 545 MB once
extracted). With them the notebook runs without a GPU, the datasets or the model checkpoints.

If you only want to read the results, you need nothing: the tables and figures are saved in the notebook.

## Download

The archive is part of the repository, so cloning it is enough:

```bash
git clone https://github.com/alessandrorancati/Segment-Those-Things-CV-Project-.git
```

## Extract

From the root of the repository:

```bash
cd evaluations/post_fine_tuning_evaluations/results
tar -xzf results.tar.gz
```

The same commands work in a Linux or macOS shell and in PowerShell (Windows 10 or later). They extract the records into this folder:

| Path | Records | Written by |
|---|---|---|
| `cluster_single_prompt/` | one prompt per segment, all models | `code/runners/run_single_prompt.py` |
| `cluster_multiprompt/` | several prompts per image; `*-scaled` are the runs on rescaled images | `code/runners/run_multi_prompt.py` |
| `cluster_distance_interference/` | two prompts at increasing distance, our models | `code/runners/run_distance_interference.py` |
| `cluster_extrapolation/` | 1 to 100 prompts per image on SA-1B, our models; one line per image | `code/runners/run_extrapolation.py` |
| `cluster_cost/` | GFLOPs and latency, measured on an NVIDIA A100 (MIG 4g.40gb) | `code/runners/measure_cost.py` |
| `timberseg_example.npz` | masks of the qualitative example | `code/utilities/make_timberseg_example.py` |

The `.jsonl` files have one JSON record per line.

## Run the notebook

The notebook needs `numpy`, `scipy`, `pandas`, `matplotlib`, `pillow`, `jinja2`, `torch` and Jupyter. Start it from its
own folder, `evaluations/post_fine_tuning_evaluations/`, because it looks for `code/` and `results/` from there.

## Run the evaluations again, from scratch

Everything needed is in [`../code/`](../code): the runners (`runners/`), the wrappers that give every model the same
interface (`wrappers/`), and the dataset download, loaders, protocol and requirements (`utilities/`). You do not need the
archive for this. The code also uses `segment_those_things/` and `training/` from this repository.

What is not in the repository:

- the code and weights of the baselines: the code is installed with `pip`, the weights are downloaded on first use;
- the datasets: `download_datasets` fetches them;
- the checkpoints of our two models: see [`weights/README.md`](../../../weights/README.md).

All the commands below are run from `evaluations/post_fine_tuning_evaluations/code/`. Replace `EVAL_DATA` with the folder
that will hold the datasets. A GPU is needed for a full run and for the latencies.

### 1. Install

```bash
python -m pip install -r ../../../requirements/evaluation.txt
```

The file lists torch, numpy, pandas, matplotlib, pillow, torchvision and `utilities/requirements_evaluation.txt`; for a
CUDA build of torch and for the cluster see [`requirements/README.md`](../../../requirements/README.md).

### 2. Download the datasets

```bash
python -m utilities.download_datasets --root EVAL_DATA --minimal --delete-archives
```

With `--minimal` the single-prompt datasets take about 11 GB and the multi-prompt ones about 1.1 GB more. If Google Drive
refuses the EgoHOS download, get the archive by hand and copy it into `EVAL_DATA/egohos/`. Read the licenses listed in
`utilities/download_datasets.py`.

### 3. Prepare the output folders

The notebook reads every `.jsonl` file of each folder, so start with empty folders: if you extracted the archive, move the
extracted folders away first, otherwise the records are counted twice.

```bash
python -c "import os; [os.makedirs('../results/cluster_' + n, exist_ok=True) for n in ('single_prompt', 'multiprompt', 'distance_interference', 'cost')]"
```

### 4. Single prompt

```bash
python -m runners.run_single_prompt --root EVAL_DATA --out ../results/cluster_single_prompt/results.jsonl --models stt-b sam-b mobile-sam efficient-sam-ti efficient-sam-s ours:../../../weights/v1@v1_step_150000.pt=ours-v1 ours:../../../weights/v2@v2_step_150000.pt=ours-v2
```

### 5. Several prompts

STT-B takes one prompt only, so it is not part of this one. The second command runs our models on the rescaled images.

```bash
python -m runners.run_multi_prompt --root EVAL_DATA --out ../results/cluster_multiprompt/results.jsonl --models sam-b mobile-sam efficient-sam-ti efficient-sam-s ours:../../../weights/v1@v1_step_150000.pt=ours-v1 ours:../../../weights/v2@v2_step_150000.pt=ours-v2
python -m runners.run_multi_prompt --root EVAL_DATA --out ../results/cluster_multiprompt/scaled.jsonl --ours-short-side 1500 --models ours:../../../weights/v1@v1_step_150000.pt=ours-v1-scaled ours:../../../weights/v2@v2_step_150000.pt=ours-v2-scaled
```

### 6. Interference by distance (our models)

```bash
python -m runners.run_distance_interference --root EVAL_DATA --out ../results/cluster_distance_interference/results.jsonl --models ours:../../../weights/v1@v1_step_150000.pt=ours-v1 ours:../../../weights/v2@v2_step_150000.pt=ours-v2
```

### 7. Computational cost

No checkpoint is needed: the cost does not depend on the weights. `v1:0.2` and `v2:0.2` are the architecture and the value
of rho of our two models.

```bash
python -m runners.measure_cost single --root EVAL_DATA --out ../results/cluster_cost/cost_single.jsonl --models stt-b sam-b mobile-sam efficient-sam-ti efficient-sam-s ours-v1=v1:0.2 ours-v2=v2:0.2
python -m runners.measure_cost resolutions --out ../results/cluster_cost/cost_resolutions.jsonl --models ours-v1=v1:0.2 ours-v2=v2:0.2
```

### 8. Qualitative example

```bash
python -m utilities.make_timberseg_example --root EVAL_DATA --ours-v1 ../../../weights/v1@v1_step_150000.pt --ours-v2 ../../../weights/v2@v2_step_150000.pt
```

### 9. Extrapolation beyond 16 prompts (our models)

It uses one SA-1B shard that was not used in the fine-tuning (which used `sa_000000` and `sa_000001`), for example
`sa_000002.tar`. The shards come from the SA-1B download page of Meta and are gzip-compressed although named `.tar`:
decompress them once, in place (about 12 GB):

```bash
python -c "import gzip, os, shutil; f = gzip.open('sa_000002.tar'); g = open('sa_000002.tmp', 'wb'); shutil.copyfileobj(f, g, 1 << 24); f.close(); g.close(); os.replace('sa_000002.tmp', 'sa_000002.tar')"
```

On Linux and macOS `gzip -dc sa_000002.tar > sa_000002.tmp && mv sa_000002.tmp sa_000002.tar` does the same (not in
PowerShell, whose `>` does not keep binary data).

The records in the archive were obtained on `sa_000002.tar`, with the default seed (0) and values of k, and with
`--max-images 1000`: of the 4688 images of the shard with at least 100 masks, 1000 are drawn at random. The draw, the
order of the segments and the prompts depend only on the shard and the seed. Every record carries the name of its image,
the seed and the values of k. One command per model:

```bash
python -c "import os; os.makedirs('../results/cluster_extrapolation', exist_ok=True)"
python -m runners.run_extrapolation --tar sa_000002.tar --out ../results/cluster_extrapolation/v1.jsonl --models ours:../../../weights/v1@v1_step_150000.pt=ours-v1 --max-images 1000
python -m runners.run_extrapolation --tar sa_000002.tar --out ../results/cluster_extrapolation/v2.jsonl --models ours:../../../weights/v2@v2_step_150000.pt=ours-v2 --max-images 1000
```

The first run writes an index next to the tar, `<tar>.index.json`: if both models run at the same time, start the second
one after the first has printed the number of images.

### Interrupted runs

The runners append to the file given with `--out` and skip what is already in it, so the same command resumes an
interrupted run. The first three also accept `--max-minutes` (stop cleanly after that time) and `--max-images` (quick
check on a random sample). The extrapolation runner also accepts `--max-minutes`. `--help` lists all the options.

The first three load all the models of the command at once and go through the images once, every model on every image,
so the records of the models alternate image by image (about 2 GB of GPU memory for the seven models of the
single-prompt command). Records written since November 2026 also carry `weights` (the start of the sha256 of our
checkpoint, `null` for the baselines) and `short_side` (`--ours-short-side`). A run stops if its output file already
holds records of the same alias made with other weights or another short side: write to another file or use another
alias. The records in the archive predate these two fields and are read as before.
