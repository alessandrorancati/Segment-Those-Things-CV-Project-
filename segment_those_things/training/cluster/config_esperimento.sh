# Impostazioni comuni dell'esperimento. DEVONO essere identiche sui due account:
# non modificate questo file su un solo account.

PROJECT_DIR="$HOME/progetto"          # dove avete estratto sttcode.tar.gz
DATA_DIR="$HOME/stt_data"             # shard SA-1B, pesi STT, checkpoint della fase 1

# Gli stessi due shard su tutti gli account: il primo fornisce anche le 500 immagini di validazione.
SHARDS=(sa_000000.tar sa_000001.tar)
STT_URL="https://huggingface.co/facebook/segment_this_thing/resolve/main/stt-b-qbkbmb5qsb4q2.pth"
STT_WEIGHTS="$DATA_DIR/stt-b.pth"

RHOS=(0.05 0.1 0.2)                   # fase 1: A lancia 0.1 e 0.2, B lancia 0.05
BLOCKS=(0 2 4 8 12)                   # fase 2: blocchi finali dell'encoder sbloccati (0 = controllo)
# Passi misurati con la prova breve (2026-11-18): circa 3 s per passo da 32 immagini.
STEPS_FASE1=12000                     # ~10 ore con rho 0.1
STEPS_FASE2=6000                      # ~5 ore
EVAL_EVERY=500                        # una valutazione costa circa 1 minuto
LR_FASE1="--lr-new 1e-3"
LR_FASE2="--lr-new 1e-4 --lr-blocks 1e-5"
GRES="gpu:4g.40gb:1"                  # una slice A100 da 40 GB
TORCH_VERSION="2.14.1"                # la stessa su entrambi gli account (build cu126)

# Ambiente Python: ~/envs/stt, oppure ~/envs/exp2 se esiste già.
if [ -x "$HOME/envs/stt/bin/python" ]; then ENV_DIR="$HOME/envs/stt"
elif [ -x "$HOME/envs/exp2/bin/python" ]; then ENV_DIR="$HOME/envs/exp2"
else ENV_DIR="$HOME/envs/stt"; fi
ENV_BIN="$ENV_DIR/bin"

TARS=""
for s in "${SHARDS[@]}"; do TARS="$TARS $DATA_DIR/$s"; done
