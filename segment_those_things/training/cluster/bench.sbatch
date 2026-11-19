#!/bin/bash
# Throughput benchmark on one GPU slice (about 5 minutes). Run it from the workspace root:
#
#   ENV_BIN=$HOME/envs/exp2/bin sbatch segment_those_things/training/cluster/bench.sbatch
#
# ENV_BIN: the bin/ folder of the conda env with torch (it is put first in PATH).
# Change --gres to measure another slice (gpu:3g.40gb, gpu:7g.80gb). The partition/QOS are
# those of the Bocconi HPC (only the stud QOS is accepted on this partition).
#SBATCH --job-name=bench_stt
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gres=gpu:4g.40gb:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
#SBATCH --output=bench_%j.out

set -euo pipefail
export PATH="${ENV_BIN:?set ENV_BIN to the bin/ folder of the env}:$PATH"
cd "${SLURM_SUBMIT_DIR}"

nvidia-smi -L
python -c "import numpy, torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

# Batch sized for a 40 GB slice; if a K runs out of memory the script says so and goes on.
python -c "
import numpy, runpy, sys
sys.argv = ['bench', '--model', 'b', '--k', '4', '16', '64', '100', '--batch-size', '8']
runpy.run_module('segment_those_things.training.bench_throughput', run_name='__main__')
"
