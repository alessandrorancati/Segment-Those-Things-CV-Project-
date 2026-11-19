#!/bin/bash
# Impacchetta i risultati da consegnare al coordinatore: config, metriche, miglior checkpoint, log.
#     bash segment_those_things/training/cluster/consegna.sh fase1     (oppure fase2, smoke)
set -euo pipefail
source "$(dirname "$0")/config_esperimento.sh"
cd "$PROJECT_DIR"
mode="${1:?uso: bash consegna.sh fase1 | fase2 | smoke}"
shopt -s nullglob
runs=(runs/${mode}*)
[ ${#runs[@]} -gt 0 ] || { echo "ERRORE: nessuna run runs/${mode}* su questo account"; exit 1; }

files=()
for r in "${runs[@]}"; do
    state=$("$ENV_BIN/python" -c "import sys; from segment_those_things.training.status import run_state; print(run_state(sys.argv[1])['stato'])" "$r")
    echo ">> $r: $state"
    [ "$state" = "COMPLETATA" ] || echo "   ATTENZIONE: $r non è completata, la consegno comunque."
    for f in config.json metrics.jsonl best.pt; do
        if [ -f "$r/$f" ]; then files+=("$r/$f"); fi
    done
done
if [ -d logs ]; then files+=(logs); fi
out="$HOME/consegna_${mode}_$(whoami).tar.gz"
tar czf "$out" "${files[@]}"
echo
echo "PRONTO: $out ($(du -h "$out" | cut -f1))"
echo "Scaricatelo sul vostro PC con (dal PC, non dal cluster):"
echo "    scp $(whoami)@INDIRIZZO_DEL_CLUSTER:$out ."
echo "e caricatelo nella cartella condivisa del gruppo."
