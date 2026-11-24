#!/bin/bash
# Scarica i dataset di valutazione in ~/eval_data tenendo solo cio' che serve e cancellando ogni archivio dopo
# l'estrazione. Sul NODO DI LOGIN, in background perche' dura a lungo:
#     nohup bash segment_those_things/evaluations/post_fine_tuning_evaluations/code/cluster/scarica_dataset.sh multi > scarica_eval.log 2>&1 &
# L'argomento dice quali dataset:
#     uno    sezione 1 (un prompt): NDD20, TimberSeg, EgoHOS, ZeroWaste-f      circa 11 GB, picco 12 GB   (default)
#     multi  sezioni 2, 5, 6, 7:    LVIS (con le immagini COCO), NDISPark, BBBC038v1, TimberSeg
#                                   circa 4 GB, picco 6 GB
#     tutti  i due gruppi insieme (TimberSeg e' in comune e si scarica una volta)
# Se si interrompe, rilanciatelo: i dataset gia' estratti non vengono ripetuti.
set -euo pipefail
source "$(dirname "$0")/config_valutazione.sh"
GRUPPO="${1:-uno}"
case "$GRUPPO" in
    uno)   LISTA=(zerowaste timberseg ndd20 egohos) ;;
    multi) LISTA=(timberseg lvis ndispark bbbc038) ;;
    tutti) LISTA=(zerowaste timberseg ndd20 egohos lvis ndispark bbbc038) ;;
    *)     echo "uso: scarica_dataset.sh uno | multi | tutti"; exit 1 ;;
esac
mkdir -p "$EVAL_DATA_DIR"
cd "$EVAL_DIR"

echo ">> Gruppo '$GRUPPO': ${LISTA[*]}"
echo ">> Spazio disponibile:"
myquota 2> /dev/null || lquota 2> /dev/null || du -sh "$HOME"
"$ENV_BIN/python" download_datasets.py --root "$EVAL_DATA_DIR" --datasets "${LISTA[@]}" --minimal --delete-archives

echo ">> Verifico i dataset (numero di immagini e di maschere; per EgoHOS prepara anche l'indice, qualche minuto)"
EVAL_DATA_DIR="$EVAL_DATA_DIR" "$ENV_BIN/python" -m pytest test_datasets_eval.py -q -p no:cacheprovider
"$ENV_BIN/python" - "$EVAL_DATA_DIR" "${LISTA[@]}" <<'EOF'
import sys
from datasets_eval import load_dataset, subsample
root, names = sys.argv[1], sys.argv[2:]
for name in names:
    items = load_dataset(name, root)
    if name in ("egohos", "zerowaste"):   # sezione 1: campione di circa 10000 maschere, come SAM
        items = subsample(items)
    print(f"{name}: {len(items)} immagini, {sum(i.n_masks for i in items)} maschere")
EOF
echo ">> Spazio usato dai dataset: $(du -sh "$EVAL_DATA_DIR" | cut -f1)"
echo ">> DATASET PRONTI."
