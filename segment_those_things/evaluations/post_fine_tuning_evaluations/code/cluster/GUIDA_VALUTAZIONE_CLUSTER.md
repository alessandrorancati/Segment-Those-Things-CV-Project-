# Guida alla valutazione post fine-tuning sul cluster

Questa guida porta sul cluster tutte le misure del notebook `post_fine_tuning_evaluations.ipynb` che hanno bisogno della GPU o di molto tempo, e spiega come riportare i risultati sul PC. Non serve capire il codice: basta eseguire i comandi nell'ordine, sul computer indicato, e controllare che l'esito sia quello descritto.

Convenzione (la stessa della guida del fine-tuning): **[PC]** nel terminale del vostro computer, **[CLUSTER]** nel terminale collegato al cluster. `MATRICOLA` e `INDIRIZZO_DEL_CLUSTER` da sostituire.

---

## La mappa: cosa si misura e con quale comando

| Sezione del notebook | Cosa | Modelli | Dataset | Comando (parte B) |
|---|---|---|---|---|
| **1** Un prompt | mIoU con un punto per segmento | STT-B, SAM-B, MobileSAM, EfficientSAM-Ti e -S, v1, v2 | NDD20, TimberSeg, EgoHOS, ZeroWaste-f | `lancia_valutazione.sh baseline` / `nostro` |
| **2, 5, 6** Multiprompt | mIoU con k = 1…16 prompt; i risultati servono anche per l'analisi per dimensione e per l'interferenza | SAM-B, MobileSAM, EfficientSAM-Ti e -S, v1, v2 (STT-B no: prende un solo prompt) | LVIS, NDISPark, BBBC038v1, TimberSeg | `lancia_valutazione.sh multi baseline` / `multi nostro` |
| **3** Costo | latenza (ms) e GFLOPs in funzione di K = 1…16 prompt | STT-B (K run in sequenza e in un batch), SAM-B, MobileSAM, EfficientSAM-Ti e -S, v1, v2 | una sola immagine (NDISPark) per il confronto; immagini casuali di 7 risoluzioni per v1 e v2 | `lancia_costo.sh prova` / `vero` |
| **7** Coppie di prompt | interferenza in funzione della distanza | solo v1 e v2 | gli stessi della 2 | `lancia_valutazione.sh coppie nostro` |

La sezione 3 (costo: latenza su GPU e GFLOPs) è nella parte B5. La sezione 4 (oltre 16 prompt) **non è ancora in questa guida**: lo script manca e verrà aggiunto.

Il modello **STT-B** esiste solo nella sezione 1. Ogni modello è un job separato e scrive un suo file di risultati; un job si può fermare e rilanciare con lo stesso comando, riprende da dove era.

---

## Ogni volta che vi collegate al cluster

I comandi usano un percorso lungo: definitelo una volta per sessione.

**[CLUSTER]**
```
cd ~/progetto_eval
C=segment_those_things/evaluations/post_fine_tuning_evaluations/code/cluster
```

Da qui in poi `bash $C/nome_script.sh` vuol dire "lo script nella cartella dei comandi". Se compare `bash: /nome_script.sh: No such file`, vi siete dimenticati di definire `C`.

---

# Parte A — Preparazione (una volta)

## A1. Lo spazio

La home ha circa 46,5 GiB. Controllate lo stato:

**[CLUSTER]**
```
myquota
du -sh ~/* ~/.[!.]* 2>/dev/null | sort -h | tail -15
```

Quanto serve (dataset e pesi; l'ambiente Python e gli shard di SA-1B, se ci sono già, sono già conteggiati):

| Cosa | Spazio finale | Picco durante il download |
|---|---|---|
| Dataset della sezione 1 (`uno`) | circa 11 GB | circa 12 GB |
| Dataset delle sezioni 2, 5, 6, 7 (`multi`) | circa 4 GB | circa 6 GB |
| Pesi dei modelli (`~/.cache/torch`) e pacchetti | circa 1,5 GB | |
| Ambiente Python da zero (solo su un account nuovo) | circa 7 GB | |

Se la quota non basta, liberate spazio **in questo ordine**, controllando ogni volta con `myquota`:

1. **Job di training ormai inutili.** Se la run lunga continua a girare o è ancora in coda e i pesi che usate sono già quelli definitivi, annullatela, altrimenti continua a scrivere checkpoint nella vostra quota:

   **[CLUSTER]**
   ```
   squeue --me -o "%.10i %.28j %.3t %.10M"
   scancel NUMERO_JOB
   ```
2. **Checkpoint intermedi della run.** In `~/progetto/runs/NOME_RUN/` servono solo `config.json` e il checkpoint che userete (per esempio `step_100000.pt`, 341 MB). I `last.pt` (circa 1 GiB l'uno) e gli altri `step_*.pt` (341 MB l'uno) si possono cancellare **dopo aver copiato sul PC il checkpoint che userete e averne confrontato l'MD5** (`md5sum` sul cluster, `Get-FileHash -Algorithm MD5` sul PC: devono coincidere).
3. **Gli shard di SA-1B** (`~/stt_data/sa_000000.tar` e `sa_000001.tar`, circa 24 GiB in tutto): servono solo per allenare. Cancellateli **solo se non farete altro training su questo account**: per riscaricarli serve il file dei link di Meta (`~/sa1b_links.txt`), che può scadere. Non cancellate `~/stt_data/stt-b.pth` (i pesi di STT-B, 360 MB).

Cancellare è irreversibile: se avete dubbi su un file, copiatelo prima sul PC.

## A2. Il codice

Il codice della valutazione è nel pacchetto `sttcode.tar.gz`, che va ricreato sul PC e ricopiato ogni volta che il codice cambia.

**[PC]**, dalla cartella del progetto:
```
python segment_those_things/training/code/crea_pacchetto.py
scp sttcode.tar.gz MATRICOLA@INDIRIZZO_DEL_CLUSTER:~/
```

**[CLUSTER]**
```
mkdir -p ~/progetto_eval
tar xzf ~/sttcode.tar.gz -C ~/progetto_eval
cd ~/progetto_eval
C=segment_those_things/evaluations/post_fine_tuning_evaluations/code/cluster
```

Il codice della valutazione va in una cartella **separata** (`~/progetto_eval`, circa 7 MB), **non sopra `~/progetto`**: finché ci sono job di training in coda, riprenderebbero con il codice che trovano in `~/progetto`. Rifare questo passo con un pacchetto aggiornato è sicuro: i risultati stanno in `~/risultati_valutazione` e non vengono toccati. Il pacchetto va creato dal branch `l4mlp`: con i flag spenti costruisce anche il modello L0, così v1 si valuta con lo stesso codice (se non coincide, il caricamento del checkpoint si ferma con un errore, vedi i problemi comuni).

## A3. Pacchetti e pesi dei modelli

Servono internet, quindi si fa sul **nodo di login**, non in un job. I pesi si salvano in `~/.cache/torch` e i job li trovano lì (i nodi di calcolo potrebbero non avere internet).

**[CLUSTER]**
```
module load miniconda3
nohup bash $C/prepara_valutazione.sh > prepara_eval.log 2>&1 &
tail -f prepara_eval.log
```

(`Ctrl+C` esce da `tail`, lo script continua.) Se l'account ha già l'ambiente del fine-tuning (`~/envs/stt`) lo riusa e aggiunge i pacchetti della valutazione; altrimenti lo crea da zero (qualche decina di minuti). Poi scarica i pesi (circa 1 GB) ed esegue i test. Deve finire con:

```
>> TUTTO OK: pacchetti e pesi pronti.
```

## A4. I dataset

Lo script scarica solo ciò che serve e cancella ogni archivio dopo l'estrazione. Si sceglie il gruppo con un argomento:

| Argomento | Dataset | Serve per |
|---|---|---|
| `uno` (il default) | NDD20, TimberSeg, EgoHOS, ZeroWaste-f | sezione 1 |
| `multi` | LVIS (con le immagini COCO), NDISPark, BBBC038v1, TimberSeg | sezioni 2, 5, 6, 7 |
| `tutti` | i due gruppi (TimberSeg una volta sola) | tutto |

**[CLUSTER]**
```
nohup bash $C/scarica_dataset.sh multi > scarica_eval.log 2>&1 &
tail -f scarica_eval.log
```

Alla fine il log deve dire, per ogni dataset, il numero di immagini e di maschere, e:

```
>> DATASET PRONTI.
```

I numeri attesi per `multi`: LVIS 4809 immagini e 50672 maschere, NDISPark 142 e 3302, BBBC038v1 670 e 29461, TimberSeg 220 e 2487.

- Se si interrompe, **rilanciate lo stesso comando**: i dataset già estratti non si ripetono.
- Se compare `Disk quota exceeded`, tornate alla parte A1.
- **EgoHOS** (solo gruppo `uno`) si scarica da Google Drive, che a volte rifiuta. Se succede, scaricate `egohos_dataset.zip` (4,5 GB) sul PC dal link nel README di EgoHOS (https://github.com/owenzlz/EgoHOS), copiatelo con `scp egohos_dataset.zip MATRICOLA@INDIRIZZO_DEL_CLUSTER:~/eval_data/egohos/` e rilanciate lo script: lo trova, lo estrae e lo cancella.

## A5. I nostri modelli

Ogni nostro modello è una cartella con **due file**: `config.json` (dice come costruire il modello e quale rho usa) e il checkpoint (i pesi). Per v2 li avete già sul PC in `v2_weights/prova_l4mlp_rho0.2_k16/` (`config.json` e `step_100000.pt`). Per v1 servono i file corrispondenti dell'account dove è stato allenato.

**[PC]** (una riga per volta; `v2` o `v1`)
```
ssh MATRICOLA@INDIRIZZO_DEL_CLUSTER "mkdir -p ~/modelli/v2"
```

**[PC]**
```
scp "C:\Users\aless\Progetto CV\v2_weights\prova_l4mlp_rho0.2_k16\config.json" MATRICOLA@INDIRIZZO_DEL_CLUSTER:~/modelli/v2/config.json
```

**[PC]**
```
scp "C:\Users\aless\Progetto CV\v2_weights\prova_l4mlp_rho0.2_k16\step_100000.pt" MATRICOLA@INDIRIZZO_DEL_CLUSTER:~/modelli/v2/step_100000.pt
```

Il nome del checkpoint può essere qualsiasi (`best.pt`, `step_100000.pt`...): lo si indica nel comando di lancio. **Decidete adesso quale usate, prima di vedere i risultati, e scrivetelo nel notebook.** Il caricamento controlla che nessun peso sia di troppo: se il codice non coincide con quello del training, il job si ferma subito con `Checkpoint with unknown parameters`.

---

# Parte B — Lanciare

Per ogni esperimento c'è prima una **prova breve** (pochi minuti, poche immagini): controlla dati, pesi (senza internet) e GPU prima di lanciare le ore vere. **Scrivete quanto tempo impiega**: serve a stimare i job veri. Il cluster limita i job per account (circa 4 in coda, 2 in esecuzione insieme: i job di una run lunga in coda contano): se un job non entra, lo script lo dice e basta **rilanciare lo stesso comando più tardi**, mette in coda quelli che mancano.

## B1. Sezione 1 — un prompt

**[CLUSTER]**
```
bash $C/lancia_valutazione.sh prova
bash $C/lancia_valutazione.sh baseline
bash $C/lancia_valutazione.sh nostro ~/modelli/v2 step_100000.pt ours-v2
```

La prova è STT-B e SAM-B su 5 immagini per dataset (quando finisce, `tail -n 30 logs/valuta_NUMERO_JOB.out` deve mostrare una tabella con valori di mIoU tra 0 e 1 e `exit code 0`). `baseline` mette in coda i cinque modelli già pronti (per uno solo: `baseline sam-b`). `nostro` mette in coda un nostro modello; per v1 `~/modelli/v1` e `ours-v1`.

## B2. Sezioni 2, 5, 6 — multiprompt

Servono i dataset del gruppo `multi` (parte A4).

**[CLUSTER]**
```
bash $C/lancia_valutazione.sh multi prova
bash $C/lancia_valutazione.sh multi prova-nostro ~/modelli/v2 step_100000.pt ours-v2
```

La prima è SAM-B su 3 immagini per dataset; la seconda il nostro modello, sullo stesso numero. Se tutte e due finiscono con `exit code 0` e un risultato per ogni dataset, lanciate i job veri:

**[CLUSTER]**
```
bash $C/lancia_valutazione.sh multi baseline
bash $C/lancia_valutazione.sh multi nostro ~/modelli/v2 step_100000.pt ours-v2
```

`multi baseline` mette in coda SAM-B, MobileSAM, EfficientSAM-Ti e -S (uno solo: `multi baseline sam-b`). Ogni modello fa tutte le immagini con almeno 2 segmenti (LVIS 4037, NDISPark 135, BBBC038v1 666, TimberSeg 217). Per i nostri modelli, per ogni immagine si valutano i segmenti da soli e i passaggi con k = 2…16 prompt insieme: sono circa 30 passaggi a immagine. Questi risultati servono alla sezione 2 e, **senza altri job**, anche alle sezioni 5 e 6.

## B3. Sezione 7 — coppie di prompt

Solo per i nostri modelli, sugli stessi dataset.

**[CLUSTER]**
```
bash $C/lancia_valutazione.sh coppie prova-nostro ~/modelli/v2 step_100000.pt ours-v2
bash $C/lancia_valutazione.sh coppie nostro ~/modelli/v2 step_100000.pt ours-v2
```

## B4. Controllare l'avanzamento

**[CLUSTER]**
```
bash $C/stato_valutazione.sh
```

Mostra i job in coda e, per ogni esperimento e modello, quanto è stato fatto (segmenti per la sezione 1, immagini per gli altri) e se è `COMPLETATO`. Gli esperimenti senza risultati non compaiono.

- Un job fermo in `PD` aspetta una GPU libera: è normale.
- Un job si ferma da solo dopo circa 23 ore (limite del cluster): se lo stato dice `in corso / da rilanciare` e non ci sono job in coda, **rilanciate esattamente lo stesso comando**; riprende dall'ultima immagine fatta.
- Se avete chiuso il terminale non succede nulla.

## B5. Sezione 3 — costo (latenza e GFLOPs)

Un **solo job** misura tutti i modelli uno dopo l'altro sulla stessa GPU, così le latenze sono confrontabili. Non servono i checkpoint: il costo non dipende dai pesi, basta il `config.json` di v1 e di v2 (variante e rho). I dati di NDISPark e i pesi dei baseline sono quelli della sezione 1.

**[CLUSTER]**
```
bash $C/lancia_costo.sh prova ~/modelli/v1 ~/modelli/v2
```

La prova dura pochi minuti (K fino a 4, due risoluzioni). Quando finisce, `tail -n 40 logs/costo_NUMERO_JOB.out` deve mostrare la GPU, una riga per ogni modello e K con i ms e i GFLOPs, e `exit code 0`. Poi:

**[CLUSTER]**
```
bash $C/lancia_costo.sh vero ~/modelli/v1 ~/modelli/v2
```

Se v1 non è ancora pronto, scrivete `-` al suo posto (`lancia_costo.sh vero - ~/modelli/v2`): si misurano baseline e v2. Quando v1 arriva, rilanciate con entrambi (`v1:RHO` se il `config.json` sta su un altro account): si aggiungono solo le misure di v1. Il job vero dura circa 1-2 ore (limite 6). Se si ferma, rilanciate lo stesso comando: salta le misure già fatte. **Non lanciate altri job sulla stessa GPU mentre gira** (le latenze ne risentirebbero: le slice MIG sono isolate, ma meglio non rischiare). I risultati sono in `~/risultati_valutazione/costo/` (`cost_single.jsonl`, `cost_resolutions.jsonl`); `consegna_valutazione.sh` li porta in `cluster_cost/`, che è dove li cerca la sezione 3 del notebook (altrimenti usa i file locali misurati su CPU, senza latenza).

---

# Parte C — Portare i risultati sul PC

Quando `stato_valutazione.sh` mostra `COMPLETATO` per i modelli che volete (anche solo alcuni: potete consegnare più volte, i file si sovrascrivono):

**[CLUSTER]**
```
bash $C/consegna_valutazione.sh
```

Crea `~/valutazione.tar.gz` (pochi MB), con i file già nelle cartelle che il notebook si aspetta, e avvisa se qualche modello non è completo. Poi, sul PC, dalla cartella del progetto:

**[PC]**
```
scp MATRICOLA@INDIRIZZO_DEL_CLUSTER:~/valutazione.tar.gz .
tar xzf valutazione.tar.gz -C segment_those_things/evaluations/post_fine_tuning_evaluations/code/results
```

Si creano `code/results/cluster/` (sezione 1), `cluster_multiprompt/` (sezioni 2, 5, 6), `cluster_pairs/` (sezione 7) e `cluster_cost/` (sezione 3). Aprite il notebook (chiudetelo e riapritelo se era già aperto) e rieseguite le celle: leggono questi file al posto dei campioni provvisori. I nostri modelli compaiono da soli (`ours-v1`, `ours-v2`).

---

## Problemi comuni

| Cosa vedete | Cosa fare |
|---|---|
| `bash: /nome_script.sh: No such file` | Non avete definito `C` in questa sessione (vedi "Ogni volta che vi collegate"). |
| `ERRORE: conda non trovato` | Eseguite prima `module load miniconda3` (A3). |
| `CondaToSNonInteractiveError` | Conda chiede di accettare i termini d'uso dei suoi canali: lo script usa già conda-forge per evitarlo; se compare lo stesso, copiate l'errore. |
| `sbatch: error: ... invalid account / partition / qos` | L'account non ha accesso alla partizione `stud` o alla sua QOS: chiedete agli amministratori quali usare, e cambiate `--partition` e `--qos` in `valuta.sbatch`. |
| `Disk quota exceeded` | Controllate con `myquota`; liberate spazio (A1) e rilanciate lo script: riprende da dove era. |
| `ERRORE: ... MD5 ...` | L'archivio è corrotto o è cambiato: cancellate il file `.zip` indicato in `~/eval_data/...` e rilanciate lo script. |
| Errore di connessione nel job (pesi, `URLError`) | I pesi non sono in `~/.cache/torch`: rifate A3 dal nodo di login. |
| `NON messo in coda, ... limite` | Limite di job per account: rilanciate lo stesso comando quando qualche job è finito. |
| `ERRORE: in ... mancano config.json o ...` | La cartella del modello non ha i due file: rifate A5. |
| `Checkpoint with unknown parameters` | Il checkpoint non corrisponde al codice: confermate che il pacchetto sia stato creato dal branch `l4mlp` e che `config.json` sia quello della stessa run. |
| `CUDA out of memory` su un'immagine | Copiate il log: indica quale immagine e quale modello. |
| `bad interpreter` o `$'\r': command not found` | Il pacchetto non è stato creato con `crea_pacchetto.py`: rifatelo (A2). |
| Il job riparte da capo | Non succede: ogni immagine già valutata è nel file `.jsonl` e viene saltata. Se `stato_valutazione.sh` mostra meno del previsto dopo un rilancio, copiate l'output. |
| Nell'avanzamento un modello ha un po' meno segmenti del previsto (per esempio 6100 su 6102) | Normale: sono segmenti con maschera vuota, che il codice scarta. |

### Comandi utili

**[CLUSTER]**
```
squeue --me                            # i vostri job
scancel NUMERO_JOB                     # annulla un job (solo se necessario)
tail -n 40 logs/valuta_NUMERO_JOB.out  # le ultime righe del log di un job
```

### Da non fare

- Non modificate i file in `segment_those_things/` sul cluster: il codice deve essere identico a quello del PC.
- Non cancellate `~/risultati_valutazione`: contiene i risultati e permette ai job di riprendere.
- Non cambiate i dataset o il numero di immagini a metà (per esempio con `--max-images`) sui file dei risultati veri: le prove usano un file separato (`prova.jsonl`).
