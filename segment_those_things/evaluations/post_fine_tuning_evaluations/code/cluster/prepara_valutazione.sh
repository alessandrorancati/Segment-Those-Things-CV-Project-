#!/bin/bash
# Installa i pacchetti della valutazione nell'ambiente del fine-tuning, scarica i pesi dei modelli
# e verifica che il codice funzioni. Una volta per account, sul NODO DI LOGIN (serve internet):
#     bash segment_those_things/evaluations/post_fine_tuning_evaluations/code/cluster/prepara_valutazione.sh
# Su un account nuovo dura 15-30 minuti: conviene lanciarlo in background (vedi la guida).
# Si puo' rilanciare: cio' che c'e' gia' non viene riscaricato.
set -euo pipefail
source "$(dirname "$0")/config_valutazione.sh"
AQUI="$(cd "$(dirname "$0")" && pwd)"

# Su un account che non ha mai fatto il fine-tuning l'ambiente non c'e': lo crea con le stesse versioni di riferimento.
if [ ! -x "$ENV_BIN/python" ]; then
    command -v conda > /dev/null || { echo "ERRORE: conda non trovato. Eseguite prima:  module load miniconda3"; exit 1; }
    echo ">> Creo l'ambiente in $ENV_DIR (qualche minuto, circa 7 GB)"
    # conda-forge soltanto: sui conda recenti i canali di default chiedono di accettare i termini d'uso (un account
    # nuovo si ferma con "CondaToSNonInteractiveError"); se conda-forge non risponde, riprova con quelli di default.
    conda create -y -p "$ENV_DIR" --override-channels -c conda-forge python=3.11         || conda create -y -p "$ENV_DIR" python=3.11
    echo ">> Installo le versioni di riferimento del training (torch, numpy, pillow...)"
    "$ENV_BIN/pip" install --quiet -r "$PROJECT_DIR/segment_those_things/training/code/requirements.txt"
fi
echo ">> Installo i pacchetti della valutazione (qualche minuto)"
"$ENV_BIN/pip" install --quiet -r "$AQUI/requisiti_valutazione.txt"

cd "$EVAL_DIR"
echo ">> Scarico i pesi di STT-B, SAM-B, MobileSAM, EfficientSAM Ti e S (circa 1 GB, in ~/.cache/torch)"
"$ENV_BIN/python" baselines.py
echo ">> Eseguo i test (1 minuto)"
"$ENV_BIN/python" -m pytest . -q -x -p no:cacheprovider
mkdir -p "$RESULTS_DIR" "$PROJECT_DIR/logs"
echo ">> TUTTO OK: pacchetti e pesi pronti."
