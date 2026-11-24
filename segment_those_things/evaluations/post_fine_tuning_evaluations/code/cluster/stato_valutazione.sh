#!/bin/bash
# Stato della valutazione: job in coda e avanzamento di ogni modello, per ogni esperimento (sezione 1, multiprompt,
# coppie). Gli esperimenti senza risultati non compaiono.
#     bash segment_those_things/evaluations/post_fine_tuning_evaluations/code/cluster/stato_valutazione.sh
source "$(dirname "$0")/config_valutazione.sh"
echo "== Job in coda / in esecuzione (PD = in attesa, R = in esecuzione)"
squeue --me -o "%.10i %.24j %.3t %.10M %R"
cd "$EVAL_DIR"
for exp in uno multi coppie; do
    case "$exp" in
        uno) titolo="Sezione 1: un prompt" ;;
        multi) titolo="Sezioni 2, 5, 6: multiprompt" ;;
        coppie) titolo="Sezione 7: coppie di prompt" ;;
    esac
    echo
    echo "== $titolo"
    "$ENV_BIN/python" stato_valutazione.py "$EVAL_DATA_DIR" "$RESULTS_DIR" "$exp"
done
echo
echo "== Spazio su disco"
myquota 2> /dev/null || lquota 2> /dev/null || du -sh "$HOME"
