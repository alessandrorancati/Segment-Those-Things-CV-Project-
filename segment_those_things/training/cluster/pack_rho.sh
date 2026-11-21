#!/bin/bash
# Packs the metrics (config.json and metrics.jsonl, a few MB, no checkpoint) of the runs of the choice of rho
# present on this account: prova_entrambi_rho*_k16 (L0) and prova_l4mlp_rho*_k16 (L4-MLP). From the folder ~/progetto:
#     bash segment_those_things/training/cluster/pack_rho.sh
set -euo pipefail
cd "$HOME/progetto"
shopt -s nullglob
files=()
for r in runs/prova_entrambi_rho*_k16 runs/prova_l4mlp_rho*_k16; do
    for f in config.json metrics.jsonl; do
        [ -f "$r/$f" ] && files+=("$r/$f")
    done
done
[ ${#files[@]} -gt 0 ] || { echo "ERROR: no run prova_*_rho*_k16 on this account"; exit 1; }
out="$HOME/rho_metrics_$(whoami).tar.gz"
tar czf "$out" "${files[@]}"
echo "READY: $out ($(du -h "$out" | cut -f1)), runs included:"
printf '   %s\n' "${files[@]}" | sed 's#/[a-z.]*$##' | sort -u
echo "From the PC:  scp $(whoami)@CLUSTER_ADDRESS:$out ."
