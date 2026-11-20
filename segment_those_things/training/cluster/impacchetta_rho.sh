#!/bin/bash
# Impacchetta le metriche (config.json e metrics.jsonl, pochi MB, niente checkpoint) delle run della scelta di rho
# presenti su questo account: prova_entrambi_rho*_k16 (L0) e prova_l4mlp_rho*_k16 (L4-MLP). Dalla cartella ~/progetto:
#     bash segment_those_things/training/cluster/impacchetta_rho.sh
set -euo pipefail
cd "$HOME/progetto"
shopt -s nullglob
files=()
for r in runs/prova_entrambi_rho*_k16 runs/prova_l4mlp_rho*_k16; do
    for f in config.json metrics.jsonl; do
        [ -f "$r/$f" ] && files+=("$r/$f")
    done
done
[ ${#files[@]} -gt 0 ] || { echo "ERRORE: nessuna run prova_*_rho*_k16 su questo account"; exit 1; }
out="$HOME/metriche_rho_$(whoami).tar.gz"
tar czf "$out" "${files[@]}"
echo "PRONTO: $out ($(du -h "$out" | cut -f1)), run incluse:"
printf '   %s\n' "${files[@]}" | sed 's#/[a-z.]*$##' | sort -u
echo "Dal PC:  scp $(whoami)@INDIRIZZO_DEL_CLUSTER:$out ."
