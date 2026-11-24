#!/bin/bash
# Mette in coda i job di valutazione. Dalla cartella del progetto ($HOME/progetto_eval).
#
# Sezione 1 (un prompt):
#   bash .../cluster/lancia_valutazione.sh prova                       prova breve (5 immagini per dataset), una volta
#   bash .../cluster/lancia_valutazione.sh baseline                    mette in coda i modelli gia' pronti che mancano
#   bash .../cluster/lancia_valutazione.sh baseline sam-b              solo quello indicato
#   bash .../cluster/lancia_valutazione.sh nostro CARTELLA_RUN CHECKPOINT ours-v1|ours-v2     un modello nostro
#
# Sezioni 2, 5 e 6 (multiprompt), stessi comandi con "multi" davanti:
#   bash .../cluster/lancia_valutazione.sh multi prova                 prova breve dei baseline (3 immagini per dataset)
#   bash .../cluster/lancia_valutazione.sh multi prova-nostro CARTELLA_RUN CHECKPOINT ours-v1|ours-v2
#   bash .../cluster/lancia_valutazione.sh multi baseline [modello]
#   bash .../cluster/lancia_valutazione.sh multi nostro CARTELLA_RUN CHECKPOINT ours-v1|ours-v2
#   Con ours-v1-scaled / ours-v2-scaled al posto di ours-v1 / ours-v2 le immagini sono portate alla scala del training
#   (lato corto 1500 px; per cambiarlo: SCALED_SHORT_SIDE=1280 bash ...). I risultati hanno quel nome (file a parte).
#
# Sezione 7 (coppie di prompt, solo i nostri modelli), con "coppie" davanti:
#   bash .../cluster/lancia_valutazione.sh coppie prova-nostro CARTELLA_RUN CHECKPOINT ours-v1|ours-v2
#   bash .../cluster/lancia_valutazione.sh coppie nostro CARTELLA_RUN CHECKPOINT ours-v1|ours-v2
#
# Un job si ferma da solo dopo 23 ore: rilanciate lo stesso comando, riprende da dove era. Un modello gia'
# completato o gia' in coda non viene rimesso in coda.
set -euo pipefail
source "$(dirname "$0")/config_valutazione.sh"
cd "$PROJECT_DIR"
mkdir -p logs "$RESULTS_DIR"

# L'esperimento: "uno" (sezione 1, il default, risultati direttamente in ~/risultati_valutazione), "multi" o "coppie"
# (risultati nelle sottocartelle omonime).
EXP=uno
case "${1:-}" in multi | coppie) EXP="$1"; shift ;; esac
mode="${1:-}"
SBATCH_FILE=segment_those_things/evaluations/post_fine_tuning_evaluations/code/cluster/valuta.sbatch
case "$EXP" in
    uno)    SCRIPT=run_evaluation.py;   OUT_DIR="$RESULTS_DIR";         PREFIX=val_;   DATASETS_EXP=("${DATASETS_VALUTAZIONE[@]}"); BASELINES=("${BASELINE_MODELS[@]}") ;;
    multi)  SCRIPT=run_multiprompt.py;  OUT_DIR="$RESULTS_DIR/multi";   PREFIX=valm_;  DATASETS_EXP=("${DATASETS_MULTI[@]}");       BASELINES=("${BASELINE_MULTI[@]}") ;;
    coppie) SCRIPT=run_pairs.py;        OUT_DIR="$RESULTS_DIR/coppie";  PREFIX=valc_;  DATASETS_EXP=("${DATASETS_MULTI[@]}");       BASELINES=() ;;
esac
mkdir -p "$OUT_DIR"

# lancia <nome del modello come lo vuole lo script> <id> [argomenti extra]
lancia() {
    local model="$1" id="$2" extra="${3:-}"
    if [ -e "$OUT_DIR/$id.completato" ]; then echo "$id: gia' COMPLETATO"; return 0; fi
    if [ -n "$(squeue --me -h -n "$PREFIX$id" -o %i)" ]; then echo "$id: gia' in coda o in esecuzione"; return 0; fi
    export ENV_BIN EVAL_DIR EVAL_DATA_DIR RESULTS_DIR OUT_DIR SCRIPT MODEL="$model" ID="$id" MAX_MINUTES=1380 EXTRA_ARGS="$extra"
    export DATASETS="${DATASETS_EXP[*]}"
    local job
    if ! job=$(sbatch --parsable --job-name="$PREFIX$id" --gres="$GRES" --time="24:00:00" "$SBATCH_FILE" 2>&1); then
        echo "$id: NON messo in coda, sbatch ha risposto: $job"
        echo "    (di solito e' il limite di job per account: rilanciate quando qualcuno dei vostri job e' finito)"
        return 1
    fi
    echo "$id: job $job in coda"
}

# prova <modelli> <argomenti extra>: un job breve, con il file dei risultati "prova" (non entra nella consegna).
prova() {
    export ENV_BIN EVAL_DIR EVAL_DATA_DIR RESULTS_DIR OUT_DIR SCRIPT MODEL="$1" ID="prova" MAX_MINUTES=40 EXTRA_ARGS="$2" \
           DATASETS="${DATASETS_EXP[*]}"
    rm -f "$OUT_DIR/prova.jsonl" "$OUT_DIR/prova.completato"
    local job
    if ! job=$(sbatch --parsable --job-name="${PREFIX}prova" --gres="$GRES" --time="00:50:00" "$SBATCH_FILE" 2>&1); then
        echo "Prova NON messa in coda, sbatch ha risposto: $job"
        echo "    (di solito e' il limite di job per account: rilanciate quando qualcuno dei vostri job e' finito)"
        exit 1
    fi
    echo "Prova: job $job in coda. Quando finisce, guardate logs/valuta_$job.out"
}

# nostro_modello <cartella> <checkpoint> <alias>: controlla i file e stampa "NOME_PER_LO_SCRIPT|ID|ARGOMENTI"
nostro_modello() {
    local run="$1" ckpt="$2" alias="$3"
    [[ "$alias" == ours-v1 || "$alias" == ours-v2 || "$alias" == ours-v1-scaled || "$alias" == ours-v2-scaled ]]         || { echo "ERRORE: l'ultimo argomento deve essere ours-v1, ours-v2, ours-v1-scaled o ours-v2-scaled" >&2; exit 1; }
    case "$run" in /*) ;; *) run="$TRAIN_DIR/$run" ;; esac   # un percorso relativo e' relativo alla cartella del training
    { [ -s "$run/config.json" ] && [ -s "$run/$ckpt" ]; } || { echo "ERRORE: in $run mancano config.json o $ckpt" >&2; exit 1; }
    # Senza i pesi di STT scaricati dal training, il job li prende da ~/.cache/torch (li ha messi prepara_valutazione.sh).
    local sttw=""; [ -s "$STT_WEIGHTS" ] && sttw="--stt-weights $STT_WEIGHTS"
    # Nei risultati il modello si chiama come l'alias, senza il percorso della cartella.
    # "-scaled": le immagini entrano alla scala del training (lato corto SCALED_SHORT_SIDE, default 1500) invece che native.
    local scale=""; [[ "$alias" == *-scaled ]] && scale="--ours-short-side ${SCALED_SHORT_SIDE:-1500}"
    echo "ours:$run@$ckpt=$alias|$alias|$sttw $scale"
}

USO="uso: lancia_valutazione.sh [multi|coppie] prova | prova-nostro CARTELLA CKPT ours-vN | baseline [modello] | nostro CARTELLA CKPT ours-vN"
case "$mode" in
    prova)
        [ "$EXP" != coppie ] || { echo "ERRORE: per le coppie la prova e' 'coppie prova-nostro ...' (serve un modello nostro)"; exit 1; }
        if [ "$EXP" = uno ]; then prova "stt-b sam-b" "--max-images 5"; else prova "sam-b" "--max-images 3"; fi ;;
    prova-nostro)
        [ "$EXP" != uno ] || { echo "ERRORE: per la sezione 1 la prova e' 'prova' (poi 'nostro')"; exit 1; }
        spec=$(nostro_modello "${2:?$USO}" "${3:?$USO}" "${4:?$USO}") || exit 1   # un errore dentro $(...) non ferma lo script da solo
        IFS='|' read -r model id extra <<< "$spec"
        if [ "$EXP" = coppie ]; then prova "$model" "--max-images 3 --anchors 2 $extra"; else prova "$model" "--max-images 3 $extra"; fi ;;
    baseline)
        [ ${#BASELINES[@]} -gt 0 ] || { echo "ERRORE: per questo esperimento non ci sono baseline (solo i nostri modelli)"; exit 1; }
        if [ -n "${2:-}" ]; then
            [[ " ${BASELINES[*]} " == *" $2 "* ]] || { echo "ERRORE: modello non previsto (${BASELINES[*]})"; exit 1; }
            lancia "$2" "$2"
        else
            for m in "${BASELINES[@]}"; do lancia "$m" "$m" || true; done
        fi ;;
    nostro)
        spec=$(nostro_modello "${2:?$USO}" "${3:?$USO}" "${4:?$USO}") || exit 1
        IFS='|' read -r model id extra <<< "$spec"
        lancia "$model" "$id" "$extra" ;;
    *)
        echo "$USO"; exit 1 ;;
esac
echo "Controllate con: bash segment_those_things/evaluations/post_fine_tuning_evaluations/code/cluster/stato_valutazione.sh"
