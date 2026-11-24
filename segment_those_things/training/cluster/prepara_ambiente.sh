#!/bin/bash
# Crea l'ambiente Python (se manca), lo allinea alle versioni di riferimento (requisiti.txt) e
# verifica che il codice funzioni. Una volta per account, sul nodo di login, dopo
# `module load miniconda3`:
#     bash segment_those_things/training/cluster/prepara_ambiente.sh
# Si può rilanciare su un ambiente già esistente: porta le versioni a quelle di riferimento.
set -euo pipefail
source "$(dirname "$0")/config_esperimento.sh"
REQUISITI="$(cd "$(dirname "$0")" && pwd)/requisiti.txt"

if [ ! -x "$ENV_BIN/python" ]; then
    if ! command -v conda > /dev/null; then
        echo "ERRORE: conda non trovato. Eseguite prima:  module load miniconda3"
        exit 1
    fi
    echo ">> Creo l'ambiente in $ENV_DIR (qualche minuto)"
    conda create -y -p "$ENV_DIR" python=3.11
fi

echo ">> Allineo i pacchetti alle versioni di riferimento (qualche minuto la prima volta)"
if ! "$ENV_BIN/pip" install --quiet -r "$REQUISITI"; then
    echo "ATTENZIONE: non riesco a installare le versioni di riferimento (vedi l'errore sopra)."
    echo "            Installo le versioni più recenti: avvisate il coordinatore."
    "$ENV_BIN/pip" install --quiet torch --index-url https://download.pytorch.org/whl/cu126
    "$ENV_BIN/pip" install --quiet numpy pillow pytest matplotlib
fi

cd "$PROJECT_DIR"
echo ">> Ambiente: $ENV_DIR ($("$ENV_BIN/python" --version))"
"$ENV_BIN/python" -m segment_those_things.training.code.env_check || \
    echo "            (l'ambiente funziona lo stesso, ma i risultati potrebbero non essere identici a quelli dell'altro account)"
echo ">> Eseguo i test (1-2 minuti)"
"$ENV_BIN/python" -m pytest segment_those_things -q -x
echo ">> TUTTO OK: ambiente pronto."
