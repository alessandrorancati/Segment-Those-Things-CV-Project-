#!/bin/bash
# Stato delle run di questo account e dei job in coda.
#     bash segment_those_things/training/cluster/stato.sh
source "$(dirname "$0")/config_esperimento.sh"
cd "$PROJECT_DIR"
echo "== Job in coda / in esecuzione (PD = in attesa, R = in esecuzione)"
squeue --me -o "%.10i %.16j %.3t %.10M %R"
echo
echo "== Run"
"$ENV_BIN/python" -m segment_those_things.training.code.status runs/*
echo
echo "== Spazio su disco"
lquota 2> /dev/null || du -sh "$HOME"
