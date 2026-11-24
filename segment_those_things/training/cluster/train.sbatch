#!/bin/bash
# One fine-tuning run (phase 1 or phase 2) on one GPU slice. Everything comes from the environment:
#
#   ENV_BIN=$HOME/envs/exp2/bin OUT=runs/p1_rho0.1 RHO=0.1 STEPS=25000 \
#   TARS="$HOME/sa1b/sa_000020.tar $HOME/sa1b/sa_000021.tar" STT_WEIGHTS=$HOME/stt_b.pth \
#   EXTRA="--lr-new 1e-3" sbatch segment_those_things/training/cluster/train.sbatch
#
# Phase 2: add RESUME_FROM=runs/p1_rho0.1/best.pt and EXTRA="--unfrozen-blocks 4 --lr-new 1e-4 --lr-blocks 1e-5".
# The job stops cleanly after MAX_MINUTES (default 1380, under the 24 h limit) with exit code 3:
# submit the same command again and it resumes from OUT/last.pt.
#
# Per-user limits of the stud QOS: 2 GPUs, 12 CPUs, 2 running jobs -> 6 CPUs per job.
#SBATCH --job-name=stt_ft
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gres=gpu:4g.40gb:1
#SBATCH --cpus-per-task=6
#SBATCH --time=24:00:00
#SBATCH --output=logs/train_%j.out

set -uo pipefail
export PATH="${ENV_BIN:?set ENV_BIN to the bin/ folder of the env}:$PATH"
# Less fragmentation of the GPU memory (allocations of varying size at every step).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs "$(dirname "${OUT:?set OUT}")"

nvidia-smi -L
ARGS=(--out "$OUT" --rho "${RHO:?set RHO}" --steps "${STEPS:?set STEPS}"
      --tars ${TARS:?set TARS} --stt-weights "${STT_WEIGHTS:?set STT_WEIGHTS}"
      --workers 5 --max-minutes "${MAX_MINUTES:-1380}")
if [ -n "${RESUME_FROM:-}" ]; then ARGS+=(--resume-from "$RESUME_FROM"); fi

# EXTRA is split on purpose (it holds several flags).
# shellcheck disable=SC2086
python -m segment_those_things.training.code.core.train "${ARGS[@]}" ${EXTRA:-}
status=$?
echo "exit code $status (0 = finished, 3 = paused by the time limit: submit again to resume)"
exit $status
