#!/bin/bash
# Il job del costo computazionale (sezione 3 del notebook: latenza e GFLOPs). UN solo job, tutte le misure una dopo
# l'altra sulla stessa GPU, cosi' le latenze di tutti i modelli sono confrontabili. Le variabili le imposta
# lancia_costo.sh. Le misure sono ripristinabili: se il job si ferma, rilanciate lo STESSO comando e salta quelle fatte.
#SBATCH --job-name=costo
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gres=gpu:4g.40gb:1
#SBATCH --cpus-per-task=6
#SBATCH --time=06:00:00
#SBATCH --output=logs/costo_%j.out

set -uo pipefail
export PATH="${ENV_BIN:?}:$PATH"
cd "${EVAL_DIR:?}"
OUT_DIR="${OUT_DIR:?}"
mkdir -p "$OUT_DIR"
nvidia-smi -L
nvidia-smi --query-gpu=name,clocks.max.sm --format=csv

# MAX_IMAGES / RESOLUTIONS vuoti = i valori di default dello script (3 immagini, 7 risoluzioni).
# shellcheck disable=SC2086
python measure_cost.py single --root "${EVAL_DATA_DIR:?}" --out "$OUT_DIR/cost_single${SUFFIX:-}.jsonl" \
    --models ${BASELINES:?} ${OURS:?} --device cuda ${EXTRA_ARGS:-}
s1=$?
# shellcheck disable=SC2086
python measure_cost.py resolutions --out "$OUT_DIR/cost_resolutions${SUFFIX:-}.jsonl" \
    --models ${OURS:?} --device cuda ${EXTRA_ARGS:-} ${RES_ARGS:-}
s2=$?
status=$((s1 || s2))
if [ $status -eq 0 ]; then touch "$OUT_DIR/costo${SUFFIX:-}${TAG:-}.completato"; fi
echo "exit code $status (0 = finito: altrimenti rilanciate lo stesso comando)"
exit $status
