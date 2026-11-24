#!/bin/bash
# Impacchetta i risultati (un file .jsonl per modello, pochi MB) in ~/valutazione.tar.gz, da scaricare con scp.
#     bash segment_those_things/evaluations/post_fine_tuning_evaluations/code/cluster/consegna_valutazione.sh
# Nell'archivio i file sono gia' nelle cartelle che il notebook si aspetta, dentro code/results:
#     cluster/              sezione 1 (un prompt)
#     cluster_multiprompt/  sezioni 2, 5, 6
#     cluster_pairs/        sezione 7
#     cluster_cost/         sezione 3 (costo: latenza e GFLOPs)
# Sul PC basta estrarlo in code/results (vedi la guida). Le prove (file "prova") non entrano.
source "$(dirname "$0")/config_valutazione.sh"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/cluster" "$STAGE/cluster_multiprompt" "$STAGE/cluster_pairs" "$STAGE/cluster_cost"

copia() {  # copia <cartella dei risultati> <cartella nell'archivio>
    local da="$1" a="$2" n=0
    [ -d "$da" ] || return 0
    for f in "$da"/*.jsonl; do
        [ -e "$f" ] || continue
        case "$(basename "$f")" in prova*) continue ;; esac
        [ -e "${f%.jsonl}.completato" ] || echo "ATTENZIONE: $(basename "$f") non e' completo (manca ${f%.jsonl}.completato)"
        cp "$f" "$STAGE/$a/"
        n=$((n + 1))
    done
    echo "$a: $n file"
}
copia "$RESULTS_DIR" cluster
copia "$RESULTS_DIR/multi" cluster_multiprompt
copia "$RESULTS_DIR/coppie" cluster_pairs
# il costo: le misure "_prova" non entrano
for f in "$RESULTS_DIR"/costo/cost_*.jsonl; do
    [ -e "$f" ] || continue
    case "$f" in *_prova.jsonl) continue ;; esac
    cp "$f" "$STAGE/cluster_cost/"
done
[ -e "$RESULTS_DIR/costo/costo.completato" ] || echo "ATTENZIONE: il costo non e' completo (manca costo.completato)"
echo "cluster_cost: $(ls "$STAGE/cluster_cost" | wc -l) file"

if [ -z "$(find "$STAGE" -name '*.jsonl' -print -quit)" ]; then echo "ERRORE: non ci sono risultati in $RESULTS_DIR"; exit 1; fi
tar czf "$HOME/valutazione.tar.gz" -C "$STAGE" cluster cluster_multiprompt cluster_pairs cluster_cost
echo "Creato ~/valutazione.tar.gz ($(du -h "$HOME/valutazione.tar.gz" | cut -f1))"
