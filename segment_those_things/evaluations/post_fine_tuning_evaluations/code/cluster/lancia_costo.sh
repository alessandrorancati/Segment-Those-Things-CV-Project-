#!/bin/bash
# Mette in coda il job del costo (sezione 3: latenza e GFLOPs). Dalla cartella del progetto ($HOME/progetto_eval).
#
#   bash .../cluster/lancia_costo.sh prova CARTELLA_V1 CARTELLA_V2     prova breve (2 risoluzioni, 1 immagine, K<=4)
#   bash .../cluster/lancia_costo.sh vero  CARTELLA_V1 CARTELLA_V2     le misure vere (un solo job, circa 1-2 ore)
#
# CARTELLA_V1 / V2 ("-" se quel modello non c'e' ancora: si misura l'altro, e si rilancia piu' tardi con entrambi) (o v1:RHO / v2:RHO, es. v1:0.1): le cartelle dei nostri modelli (quelle della sezione 1, es. ~/modelli/v1): serve solo il
# config.json (variante e rho): i pesi non cambiano il costo, quindi il checkpoint non serve.
# Un job gia' completato o gia' in coda non viene rimesso in coda.
set -euo pipefail
source "$(dirname "$0")/config_valutazione.sh"
cd "$PROJECT_DIR"
mkdir -p logs "$RESULTS_DIR"

USO="uso: lancia_costo.sh prova|vero CARTELLA_V1|v1:RHO|- CARTELLA_V2|v2:RHO|-"
mode="${1:?$USO}"; v1="${2:?$USO}"; v2="${3:?$USO}"
# Ogni modello: una cartella con config.json, oppure "v1:RHO" / "v2:RHO" (L0 / L4-MLP con quel rho) se il config.json
# sta su un altro account.
spec() {  # spec <nome> <cartella o vN:RHO>
    case "$2" in
        v1:* | v2:*) echo "$1=$2" ;;
        *) local d; d="$(eval echo "$2")"
           [ -s "$d/config.json" ] || { echo "ERRORE: manca $2/config.json (oppure scrivete v1:RHO / v2:RHO)" >&2; exit 1; }
           echo "$1=run:$(cd "$d" && pwd)" ;;
    esac
}
# "-" al posto di un modello = non ancora disponibile: si misura quello che c'e'. Quando arriva, si rilancia con
# entrambi: le misure gia' fatte (baseline e l'altro modello) non si ripetono, si aggiunge solo il nuovo.
OURS=""; TAG=""
if [ "$v1" != "-" ]; then OURS="$(spec ours-v1 "$v1")" || exit 1; TAG="${TAG}_v1"; fi
if [ "$v2" != "-" ]; then OURS="$OURS $(spec ours-v2 "$v2")" || exit 1; TAG="${TAG}_v2"; fi
[ -n "$OURS" ] || { echo "ERRORE: serve almeno un nostro modello"; exit 1; }

OUT_DIR="$RESULTS_DIR/costo"
mkdir -p "$OUT_DIR"
SBATCH_FILE=segment_those_things/evaluations/post_fine_tuning_evaluations/code/cluster/costo.sbatch
export ENV_BIN EVAL_DIR EVAL_DATA_DIR OUT_DIR
export BASELINES="stt-b sam-b mobile-sam efficient-sam-ti efficient-sam-s"
export OURS TAG

case "$mode" in
    prova)
        export SUFFIX="_prova" EXTRA_ARGS="--kmax 4 --repeats 5" RES_ARGS="--resolutions 640x480 1920x1080 --images 1"
        rm -f "$OUT_DIR"/cost_*_prova.jsonl "$OUT_DIR"/costo_prova*.completato
        time_limit="00:40:00"; name="costo_prova" ;;
    vero)
        export SUFFIX="" EXTRA_ARGS="" RES_ARGS=""
        if [ -e "$OUT_DIR/costo$TAG.completato" ]; then echo "costo: gia' COMPLETATO"; exit 0; fi
        time_limit="06:00:00"; name="costo" ;;
    *) echo "$USO"; exit 1 ;;
esac
if [ -n "$(squeue --me -h -n "$name" -o %i)" ]; then echo "$name: gia' in coda o in esecuzione"; exit 0; fi
job=$(sbatch --parsable --job-name="$name" --gres="$GRES" --time="$time_limit" "$SBATCH_FILE") \
    || { echo "NON messo in coda (di solito e' il limite di job per account: rilanciate piu' tardi)"; exit 1; }
echo "$name: job $job in coda. Log: logs/costo_$job.out"
