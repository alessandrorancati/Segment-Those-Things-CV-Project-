#!/bin/bash
# Mette in coda una run di fine-tuning. Dalla cartella del progetto:
#     bash segment_those_things/training/cluster/lancia.sh smoke          (prova breve, solo una volta)
#     bash segment_those_things/training/cluster/lancia.sh fase1 0.1      (fase 1 con rho = 0.1)
#     bash segment_those_things/training/cluster/lancia.sh fase2 4        (fase 2 con 4 blocchi sbloccati)
#     bash segment_those_things/training/cluster/lancia.sh fase2dec 0     (fase 2 con 0 blocchi + decoder sbloccato)
#     bash segment_those_things/training/cluster/lancia.sh prova decoder 0.1   (prova breve di diagnosi,
#         solo su indicazione del coordinatore: encoder | decoder | entrambi | l4mlp | k4 | overfit, con il rho dato;
#         un quarto argomento opzionale cambia il learning rate dei pesi di STT, per esempio 5e-5; un quinto
#         limita il numero di prompt in allenamento, per esempio 4: la validazione resta a 100)
# Se una run si è fermata per il limite di tempo, rilanciate LO STESSO comando: riprende da dove era.
set -euo pipefail
source "$(dirname "$0")/config_esperimento.sh"
cd "$PROJECT_DIR"
mode="${1:-}"
TIME="24:00:00"; MAXMIN=1380; RESUME=""
case "$mode" in
    smoke)
        OUT=runs/smoke; RHO=0.1; STEPS=200; TIME="01:00:00"; MAXMIN=50
        EXTRA="$LR_FASE1 --eval-every 100 --ckpt-every 100 --val-images 100" ;;
    fase1)
        RHO="${2:?indicate il rho, uno tra: ${RHOS[*]}}"
        [[ " ${RHOS[*]} " == *" $RHO "* ]] || { echo "ERRORE: rho $RHO non previsto (${RHOS[*]})"; exit 1; }
        OUT="runs/fase1_rho$RHO"; STEPS=$STEPS_FASE1; EXTRA="$LR_FASE1 --eval-every $EVAL_EVERY" ;;
    fase2)
        N="${2:?indicate il numero di blocchi, uno tra: ${BLOCKS[*]}}"
        [[ " ${BLOCKS[*]} " == *" $N "* ]] || { echo "ERRORE: blocchi $N non previsti (${BLOCKS[*]})"; exit 1; }
        RESUME="$DATA_DIR/fase1_best.pt"
        [ -s "$RESUME" ] || { echo "ERRORE: manca $RESUME (il checkpoint della fase 1 che vi manda il coordinatore)"; exit 1; }
        RHO=$("$ENV_BIN/python" -c "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['config']['rho'])" "$RESUME")
        OUT="runs/fase2_n$N"; STEPS=$STEPS_FASE2; EXTRA="$LR_FASE2 --unfrozen-blocks $N --eval-every $EVAL_EVERY" ;;
    fase2dec)
        N="${2:?indicate il numero di blocchi, uno tra: ${BLOCKS[*]}}"
        [[ " ${BLOCKS[*]} " == *" $N "* ]] || { echo "ERRORE: blocchi $N non previsti (${BLOCKS[*]})"; exit 1; }
        RESUME="$DATA_DIR/fase1_best.pt"
        [ -s "$RESUME" ] || { echo "ERRORE: manca $RESUME (il checkpoint della fase 1 che vi manda il coordinatore)"; exit 1; }
        RHO=$("$ENV_BIN/python" -c "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['config']['rho'])" "$RESUME")
        OUT="runs/fase2_n${N}_dec"; STEPS=$STEPS_FASE2
        EXTRA="$LR_FASE2 --unfrozen-blocks $N --unfreeze-decoder --eval-every $EVAL_EVERY" ;;
    prova)
        WHAT="${2:?indicate cosa sbloccare: encoder | decoder | entrambi}"
        RHO="${3:?indicate il rho, uno tra: ${RHOS[*]}}"
        [[ " ${RHOS[*]} " == *" $RHO "* ]] || { echo "ERRORE: rho $RHO non previsto (${RHOS[*]})"; exit 1; }
        MORE=""; STEPS=2000; EVALS=250; CKPT=500; LRB="${4:-1e-5}"; SUFFIX=""
        [ "$LRB" = "1e-5" ] || SUFFIX="_lr$LRB"
        KMAX="${5:-}"
        case "$WHAT" in
            encoder) UNFREEZE="--unfrozen-blocks 12" ;;
            decoder) UNFREEZE="--unfreeze-decoder" ;;
            entrambi) UNFREEZE="--unfrozen-blocks 12 --unfreeze-decoder" ;;
            # L4-MLP: un solo MLP di posizione (ingresso x, y, livello) condiviso tra i token del contesto e i
            # prompt (il prompt ha livello 0); il prompt e' un quinto token con auto-attenzione per prompt e il
            # decoder gira una volta per prompt su una copia propria del contesto. La memoria dell'uscita cresce
            # con K x N: il budget dei micro-batch e' piu' piccolo (cambia solo come si dividono le immagini).
            l4mlp) UNFREEZE="--unfrozen-blocks 12 --unfreeze-decoder"
                   MORE="--shared-mlp-position --prompt-as-token --per-prompt-decoding --budget 300000" ;;
            # Come entrambi, ma allenando con al massimo 4 prompt per immagine (la validazione resta a 100).
            k4) UNFREEZE="--unfrozen-blocks 12 --unfreeze-decoder"; MORE="--max-prompts 4 --val-max-prompts 100" ;;
            # Come entrambi, ma su sole 64 immagini e al massimo 4 prompt: la loss di TRAINING deve scendere
            # molto sotto il livello delle altre prove (se non succede, c'è un problema nella catena dati-modello-loss).
            overfit) UNFREEZE="--unfrozen-blocks 12 --unfreeze-decoder"; STEPS=400; EVALS=100; CKPT=200
                     MORE="--train-images 64 --max-prompts 4 --val-max-prompts 100" ;;
            *) echo "ERRORE: scegliete encoder, decoder, entrambi, l4mlp, k4 o overfit"; exit 1 ;;
        esac
        # Come la fase 1 (stessi dati, stesso ordine, stesso riscaldamento), solo 2000 passi: le curve
        # si confrontano con quelle della fase 1 agli stessi passi.
        # VALK=16 davanti al comando: la validazione si ferma a 16 prompt invece di 100 (piu' veloce, coerente con K<=16).
        if [ -n "$KMAX" ]; then MORE="$MORE --max-prompts $KMAX --val-max-prompts ${VALK:-100}"; SUFFIX="${SUFFIX}_k$KMAX"; fi
        # DA=runs/<altra_run>/last.pt davanti al comando parte dai pesi di un'altra run (per esempio per
        # passare da K <= 4 a K <= 16): la nuova run ha un nome diverso e riparte dal passo 0.
        RESUME="${DA:-}"
        [ -z "$RESUME" ] || SUFFIX="${SUFFIX}_cont"
        if [ -n "$RESUME" ] && [ ! -s "$RESUME" ]; then echo "ERRORE: manca il checkpoint $RESUME"; exit 1; fi
        # PASSI=8000 davanti al comando allunga la prova: riprende dall'ultimo salvataggio della stessa cartella.
        STEPS="${PASSI:-$STEPS}"
        TIME="04:00:00"; MAXMIN=225
        if [ "$STEPS" -gt 2500 ]; then TIME="08:00:00"; MAXMIN=470; fi
        # LUNGA=1 davanti al comando: job da 24 ore (si ferma a 23 ore e salva), per run notturne.
        if [ -n "${LUNGA:-}" ]; then TIME="24:00:00"; MAXMIN=1380; fi
        OUT="runs/prova_${WHAT}_rho${RHO}${SUFFIX}"
        # KEEP=8000 davanti al comando: tiene anche una copia permanente dei pesi (step_8000.pt, step_16000.pt...)
        # ogni 8000 passi, per fare la diagnostica a un passo preciso anche se la run va avanti.
        [ -z "${KEEP:-}" ] || MORE="$MORE --keep-every $KEEP"
        EXTRA="$LR_FASE1 --lr-blocks $LRB $UNFREEZE $MORE --eval-every $EVALS --ckpt-every $CKPT" ;;
    *)
        echo "uso: bash lancia.sh smoke | fase1 <rho> | fase2 <blocchi> | fase2dec <blocchi> | prova <encoder|decoder|entrambi|l4mlp|k4|overfit> <rho>"; exit 1 ;;
esac

for f in $TARS "$STT_WEIGHTS"; do
    [ -s "$f" ] || { echo "ERRORE: manca $f: eseguite prima scarica_dati.sh"; exit 1; }
done
NAME=$(basename "$OUT")
if [ -z "${DOPO:-}" ] && [ -n "$(squeue --me -h -n "$NAME" -o %i)" ]; then
    echo "La run $NAME è già in coda o in esecuzione: non la rilancio."; exit 0
fi
if [ -d "$OUT" ]; then
    state=$("$ENV_BIN/python" -c "import sys; from segment_those_things.training.status import run_state; print(run_state(sys.argv[1], int(sys.argv[2]))['stato'])" "$OUT" "$STEPS")
    if [ "$state" = "COMPLETATA" ]; then echo "La run $NAME è già COMPLETATA."; exit 0; fi
fi

mkdir -p logs
export ENV_BIN OUT RHO STEPS TARS STT_WEIGHTS EXTRA RESUME_FROM="$RESUME" MAX_MINUTES="$MAXMIN"
# DOPO=<id del job> davanti al comando: il job parte quando quello indicato e' finito (comunque sia finito).
# CATENA=n: mette in coda n job uno dopo l'altro (ognuno riprende dall'ultimo salvataggio; se la run ha
# gia' raggiunto i passi richiesti i job successivi finiscono subito). Utile con LUNGA=1 e PASSI grande.
PREV="${DOPO:-}"
for i in $(seq 1 "${CATENA:-1}"); do
    DEP=""; [ -z "$PREV" ] || DEP="--dependency=afterany:$PREV"
    PREV=$(sbatch --parsable $DEP --job-name="$NAME" --gres="$GRES" --time="$TIME" segment_those_things/training/cluster/train.sbatch)
    echo "Job $PREV in coda ($i di ${CATENA:-1})${DEP:+, dopo $DEP}"
done
echo "Run $NAME (rho $RHO, $STEPS passi) messa in coda. Controllate con: bash segment_those_things/training/cluster/stato.sh"
