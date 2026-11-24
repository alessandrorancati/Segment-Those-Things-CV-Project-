# Impostazioni della valutazione post fine-tuning sul cluster. Riusa quelle del fine-tuning
# (PROJECT_DIR, ENV_BIN, GRES, STT_WEIGHTS): non vanno ripetute qui.
source "$(dirname "${BASH_SOURCE[0]}")/../../../../training/cluster/config_esperimento.sh"

# Il codice della valutazione puo' stare in una cartella diversa da quella del training (consigliato finche' i
# training girano: ~/progetto_eval): PROJECT_DIR e' la cartella in cui si trova questo file. TRAIN_DIR e' quella del
# training (~/progetto), dove stanno le run (runs/...).
TRAIN_DIR="$PROJECT_DIR"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)"

EVAL_DIR="$PROJECT_DIR/segment_those_things/evaluations/post_fine_tuning_evaluations/code"
EVAL_DATA_DIR="$HOME/eval_data"                 # i 4 dataset di valutazione (circa 11 GB)
RESULTS_DIR="$HOME/risultati_valutazione"       # fuori dal codice: ri-estrarre il pacchetto non li cancella

# I modelli gia' pronti, da valutare subito (anche prima che il nostro training sia finito).
BASELINE_MODELS=(stt-b sam-b mobile-sam efficient-sam-ti efficient-sam-s)
DATASETS_VALUTAZIONE=(ndd20 timberseg egohos zerowaste)   # sezione 1: un prompt

# Sezioni 2, 5, 6 (multiprompt) e 7 (coppie): dataset con molti segmenti per immagine. STT-B non prende piu' prompt
# insieme, quindi non e' tra i baseline.
BASELINE_MULTI=(sam-b mobile-sam efficient-sam-ti efficient-sam-s)
DATASETS_MULTI=(lvis ndispark bbbc038 timberseg)

# Nome sicuro (per i file) di un modello: ours:runs/x@best.pt -> ours_runs_x_best.pt
id_modello() { echo "$1" | tr ':/@' '___'; }
