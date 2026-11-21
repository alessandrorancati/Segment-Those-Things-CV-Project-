# Istruzioni per il secondo account: ambiente identico e dati

Questo documento è l'unica cosa che ti serve per partire. Per il quadro generale c'è la guida completa (`Guida_cluster_finetuning.pdf`); le run da lanciare dopo questa preparazione sono nelle istruzioni dedicate (`Istruzioni_rho_L0.pdf`).

**Obiettivo:** avere sul tuo account del cluster lo stesso ambiente Python del coordinatore (stesse versioni di PyTorch, numpy e pillow) e gli stessi dati.

Nei comandi sostituisci:

- `MATRICOLA` con il tuo nome utente del cluster;
- `INDIRIZZO_DEL_CLUSTER` con l'indirizzo che usi per `ssh`.

Se serve la VPN dell'università, attivala prima.

**[PC]** = terminale del tuo computer. **[CLUSTER]** = terminale collegato al cluster (dopo `ssh`).

---

## Cosa ti deve mandare il coordinatore

1. `sttcode.tar.gz`: il codice e l'elenco esatto delle versioni dei pacchetti (non crearlo tu: contiene script convertiti per Linux).
2. Questo documento e `Guida_cluster_finetuning.pdf`.

Serve inoltre il **file dei link del dataset SA-1B**: scaricalo tu dalla pagina di Meta (cerca "Segment Anything SA-1B download", accetta la licenza e scarica il file di testo con i link). Non usare il file di un altro: i link sono personali e scadono dopo alcuni giorni.

---

## Passo 1 — Copiare il codice sul cluster

**[PC]** dalla cartella dove hai scaricato `sttcode.tar.gz`:

```
scp sttcode.tar.gz MATRICOLA@INDIRIZZO_DEL_CLUSTER:~/
```

**[PC]** collegati:

```
ssh MATRICOLA@INDIRIZZO_DEL_CLUSTER
```

**[CLUSTER]** estrai il codice:

```
mkdir -p ~/progetto
tar xzf ~/sttcode.tar.gz -C ~/progetto
cd ~/progetto
```

## Passo 2 — Controllare lo spazio

**[CLUSTER]**

```
lquota
```

Servono almeno **36 GB liberi** (il limite è 50 GB). Se ne hai meno, libera spazio cancellando file che non ti servono, oppure scrivi al coordinatore prima di andare avanti: i dati occupano circa 24 GB e durante la decompressione ne servono per qualche minuto circa 36.

## Passo 3 — Ambiente Python identico a quello del coordinatore

**[CLUSTER]**

```
cd ~/progetto
module load miniconda3
bash segment_those_things/training/cluster/prepara_ambiente.sh
```

Lo script crea l'ambiente (se non esiste) e installa **esattamente le versioni elencate in `requisiti.txt`**, che sono quelle dell'ambiente del coordinatore. Richiede alcuni minuti e circa 6–7 GB.

Verso la fine deve stampare:

```
VERSIONI OK: l'ambiente coincide con quello di riferimento.
```

e alla fine:

```
>> TUTTO OK: ambiente pronto.
```

**Se invece compare `ATTENZIONE`** (versioni diverse o un errore di installazione): copia tutto l'output e mandalo al coordinatore **prima di andare avanti**. Non lanciare run con un ambiente diverso: i risultati dei due account non sarebbero confrontabili.

## Passo 4 — Scaricare i dati

**[PC]** copia sul cluster il file dei link scaricato da Meta:

```
scp NOME_DEL_FILE_SCARICATO.txt MATRICOLA@INDIRIZZO_DEL_CLUSTER:~/sa1b_links.txt
```

**[CLUSTER]** avvia il download (continua anche se chiudi la connessione):

```
cd ~/progetto
nohup bash segment_those_things/training/cluster/scarica_dati.sh ~/sa1b_links.txt > ~/scarica.log 2>&1 &
```

**[CLUSTER]** segui l'avanzamento (`Ctrl+C` esce dalla visualizzazione, il download continua):

```
tail -f ~/scarica.log
```

Richiede circa 20–50 minuti (download e decompressione). Alla fine devi vedere, nell'ordine:

- `50 immagini lette correttamente`
- `images 50, segments ..., mismatches 0`
- `>> DATI PRONTI.`

Se `mismatches` non è 0, o compare un errore, **fermati** e manda al coordinatore le ultime 20 righe di `~/scarica.log`. Se il download si interrompe, rilancia lo stesso comando: riparte dai file mancanti. Un errore 403 vuol dire che i link sono scaduti: riscarica il file da Meta.

Importante: gli **stessi due shard** (`sa_000000.tar` e `sa_000001.tar`) devono essere presenti su entrambi gli account. Lo script scarica proprio quelli: non cambiarli, altrimenti i confronti tra le run non sono validi.

## Fatto

Quando il passo 4 si conclude con `>> DATI PRONTI.` hai finito la preparazione: segui le istruzioni per le run di rho (`Istruzioni_rho_L0.pdf`).

---

## Da non fare

- Non modificare i file in `~/progetto/segment_those_things/` né `config_esperimento.sh`: le impostazioni devono essere identiche sui due account.
- Non cancellare `~/progetto/runs`: le run lunghe riprendono dai checkpoint che contiene.
