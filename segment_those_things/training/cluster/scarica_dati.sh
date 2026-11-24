#!/bin/bash
# Scarica i pesi STT-B e i due shard SA-1B in ~/stt_data, li decomprime, li verifica e li indicizza.
# Argomento: il file dei link SA-1B fornito da Meta (righe "nome_file<TAB>link").
#     nohup bash segment_those_things/training/cluster/scarica_dati.sh ~/sa1b_links.txt > scarica.log 2>&1 &
# Se si interrompe, rilanciatelo: i file già pronti non vengono riscaricati né rielaborati.
#
# Gli shard di SA-1B si chiamano .tar ma sono compressi con gzip: il lettore del training ha
# bisogno di un tar non compresso, quindi ogni shard viene decompresso una volta (~12 GB ciascuno).
# Si lavora uno shard alla volta, per non superare la quota (picco: compresso + decompresso).
set -euo pipefail
source "$(dirname "$0")/config_esperimento.sh"
LINKS="${1:?uso: bash scarica_dati.sh <file dei link SA-1B>}"
mkdir -p "$DATA_DIR"

is_gzip() { [ "$(head -c 2 "$1" | od -An -tx1 | tr -d ' \n')" = "1f8b" ]; }

if [ ! -s "$STT_WEIGHTS" ]; then
    echo ">> Scarico i pesi STT-B (~360 MB)"
    curl -L --fail --retry 3 -o "$STT_WEIGHTS.part" "$STT_URL"
    mv "$STT_WEIGHTS.part" "$STT_WEIGHTS"
fi
echo ">> Pesi STT-B: $(du -h "$STT_WEIGHTS" | cut -f1)"

for shard in "${SHARDS[@]}"; do
    dest="$DATA_DIR/$shard"
    rm -f "$dest.tmp"
    if [ -s "$dest" ] && ! is_gzip "$dest"; then
        echo ">> $shard già pronto"
        continue
    fi
    if [ ! -s "$dest" ]; then
        # tr: the file from Meta has Windows line endings, a trailing \r would break the URL.
        url=$(awk -v f="$shard" '$1 == f {print $2}' "$LINKS" | tr -d '\r')
        if [ -z "$url" ]; then echo "ERRORE: $shard non è nel file dei link $LINKS"; exit 1; fi
        echo ">> Scarico $shard (~11 GB)"
        curl -L --fail --retry 3 -o "$dest.part" "$url"
        mv "$dest.part" "$dest"
    fi
    if is_gzip "$dest"; then
        echo ">> Decomprimo $shard (qualche minuto)"
        gzip -dc "$dest" > "$dest.tmp"
        rm -f "$dest" "$dest.index.json"
        mv "$dest.tmp" "$dest"
    fi
    echo ">> Verifico $shard"
    tar -tf "$dest" > /dev/null
done

cd "$PROJECT_DIR"
for shard in "${SHARDS[@]}"; do
    echo ">> Indicizzo $shard"
    "$ENV_BIN/python" -c "import sys; from segment_those_things.training.code.core.sa1b import index_tar; print(len(index_tar(sys.argv[1])), 'immagini')" "$DATA_DIR/$shard"
done
echo ">> Verifico la lettura delle immagini (deve dire: immagini lette correttamente)"
"$ENV_BIN/python" - "$DATA_DIR/${SHARDS[0]}" <<'EOF'
import io, sys
from PIL import Image
from segment_those_things.training.code.core.sa1b import index_tar
path = sys.argv[1]
records = index_tar(path)
with open(path, "rb") as f:
    for r in records[:: max(1, len(records) // 50)]:
        f.seek(r["jpg"][0])
        Image.open(io.BytesIO(f.read(r["jpg"][1]))).verify()
print("50 immagini lette correttamente")
EOF
echo ">> Verifico la lettura delle maschere (deve dire mismatches 0)"
"$ENV_BIN/python" -m segment_those_things.training.code.check_sa1b "$DATA_DIR/${SHARDS[0]}" --images 50
echo ">> Spazio usato: $(du -sh "$DATA_DIR" | cut -f1)"
echo ">> DATI PRONTI."
