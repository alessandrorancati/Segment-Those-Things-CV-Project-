#!/bin/bash
# Un job di valutazione: un modello su tutti i dataset, su una slice di GPU. Tutto arriva dall'ambiente
# (lo imposta lancia_valutazione.sh): SCRIPT e' lo script Python dell'esperimento (run_evaluation.py, run_multiprompt.py
# o run_pairs.py), OUT_DIR la cartella dei risultati. Il job si ferma da solo dopo MAX_MINUTES (codice di uscita 3):
# rilanciate lo STESSO comando e riprende da dove era.
#SBATCH --job-name=valuta
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gres=gpu:4g.40gb:1
#SBATCH --cpus-per-task=6
#SBATCH --time=24:00:00
#SBATCH --output=logs/valuta_%j.out

set -uo pipefail
export PATH="${ENV_BIN:?}:$PATH"
cd "${EVAL_DIR:?}"
OUT_DIR="${OUT_DIR:-${RESULTS_DIR:?}}"
mkdir -p "$OUT_DIR"
nvidia-smi -L

# EXTRA_ARGS contiene piu' opzioni: la divisione e' voluta.
# shellcheck disable=SC2086
python "${SCRIPT:-run_evaluation.py}" --root "${EVAL_DATA_DIR:?}" --out "$OUT_DIR/${ID:?}.jsonl" \
    --models ${MODEL:?} --datasets ${DATASETS:?} --device cuda \
    --max-minutes "${MAX_MINUTES:-1380}" ${EXTRA_ARGS:-}
status=$?
if [ $status -eq 0 ]; then touch "$OUT_DIR/$ID.completato"; fi
echo "exit code $status (0 = finito, 3 = fermato dal limite di tempo: rilanciate lo stesso comando)"
exit $status
