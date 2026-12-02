# Requirements

The libraries the project needs, by part. Python 3.11 or later (the evaluation hashes the checkpoints with
`hashlib.file_digest`, new in 3.11; the cluster environment is Python 3.11). Nothing of the project itself needs
installing: the code is run from the repository.

| File | For | Libraries |
|---|---|---|
| [`../requirements.txt`](../requirements.txt) | everything (the same as `notebooks.txt`) | all of the below |
| [`base.txt`](base.txt) | the model package and its demo, training, the rho analysis scripts | torch, numpy, pillow, matplotlib |
| [`evaluation.txt`](evaluation.txt) | the post-fine-tuning evaluation code | `base.txt` + torchvision, pandas, and [`requirements_evaluation.txt`](../evaluations/post_fine_tuning_evaluations/code/utilities/requirements_evaluation.txt): the four baselines (STT, SAM, MobileSAM, EfficientSAM, each pinned to a commit), timm, scipy, gdown |
| [`notebooks.txt`](notebooks.txt) | the four notebooks | `evaluation.txt` + jupyter, jinja2 |
| [`hpc_cu126.txt`](hpc_cu126.txt) | the cluster (Linux, CUDA 12.6), exact versions | the environment the released models were trained in (torch 2.14.1+cu126, numpy 2.4.6, pillow 13.0.0, ...) + torchvision 0.29.1+cu126 + `evaluation.txt` |

## Install

Everything, on any machine, from the root of the repository:

```bash
python -m pip install -r requirements.txt
```

Only one part: `python -m pip install -r requirements/base.txt` (or `evaluation.txt`, `notebooks.txt`).

**GPU.** On Linux the torch of PyPI is already a CUDA build; on Windows it is the CPU build. For a given CUDA version,
install torch and torchvision from PyTorch's index first, then the rest, for example with CUDA 12.6:

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

**The cluster.** The exact versions of the training environment, in a new conda environment (conda-forge only, and no
pip cache, since the home folder of the GPU nodes is small):

```bash
conda create -y -p ~/envs/stt --override-channels -c conda-forge python=3.11
~/envs/stt/bin/python -m pip install --no-cache-dir -r requirements/hpc_cu126.txt
```

## Windows, macOS and Linux

The code and the commands of the READMEs are the same on every system.

- Every command is one line, `python -m ...` or `python path/to/script.py`, with `/` in the paths (Windows accepts
  it): it runs unchanged in bash and zsh (Linux, macOS), PowerShell and cmd (Windows). Two things depend on the
  shell or the system: `~` is expanded only by bash and zsh, so on Windows write the whole path; and where the
  interpreter is called `python3` (macOS and Linux outside a virtual environment), write `python3` for `python`.
- GPU: CUDA, on Linux and Windows. macOS has no CUDA, so everything runs on the CPU there: the evaluation runners and
  the demo fall back to the CPU when CUDA is missing, and training picks it by default. Apple's MPS is not used.
- Training: the data loader workers start with `spawn` on Windows and macOS and with `fork` on Linux. The steps are
  the same either way (they depend only on the seed, the epoch and the step); `--workers 0` loads them in the main
  process.
- The files the code writes (the `.jsonl` records, `metrics.jsonl`, `config.json`, the index caches) are UTF-8 with
  LF line endings on every system, so records made on different machines can be put together.
- [`.gitattributes`](../.gitattributes) keeps the text files stored with LF line endings, whatever the system of the
  commit.

## What is not here

- the checkpoints of our two models: see [`weights/README.md`](../weights/README.md);
- the weights of STT-B (the starting point of the fine-tuning) and of the baselines: downloaded on first use into
  torch's hub cache; on a machine whose compute nodes have no internet, fetch them once beforehand with
  `python -m wrappers.baselines_wrapper` from `evaluations/post_fine_tuning_evaluations/code/`;
- the datasets: `python -m utilities.download_datasets` (see
  [`evaluations/post_fine_tuning_evaluations/results/README.md`](../evaluations/post_fine_tuning_evaluations/results/README.md)).

## Versions

The lower bounds of `base.txt` are the versions the code was run with: torch 2.14.1+cu126 on the cluster (training
and evaluation) and 2.15.0 on CPU, numpy 2.4.6, pillow 13.0.0, matplotlib 3.11.2. The other libraries have no bound.
Results are reproduced bit for bit only with the same versions of torch, numpy and pillow on the same kind of
hardware: compare numbers within one environment.
