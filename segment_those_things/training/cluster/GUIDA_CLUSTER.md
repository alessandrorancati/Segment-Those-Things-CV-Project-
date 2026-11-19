# Guida al fine-tuning sul cluster HPC

Questa guida spiega, passo per passo, come ognuno di noi due lancia la sua parte del fine-tuning sul cluster dell'università e come i risultati arrivano al coordinatore, che li riunisce e produce grafici e tabelle.

Non serve capire il codice: basta eseguire i comandi nell'ordine, sul computer indicato, e controllare che l'esito sia quello descritto.

---

## Come leggere i comandi

Ogni blocco di comandi indica dove va eseguito:

- **[PC]**: nel terminale del vostro computer (su Windows: PowerShell; su Mac: Terminale).
- **[CLUSTER]**: nel terminale collegato al cluster, cioè dopo `ssh`.

Nei comandi sostituite:

- `MATRICOLA` con il vostro nome utente del cluster;
- `INDIRIZZO_DEL_CLUSTER` con l'indirizzo che usate per collegarvi con `ssh` (lo stesso per tutti).

Se serve la VPN dell'università per raggiungere il cluster, attivatela prima.

---

## Chi fa cosa

Il **coordinatore** (A) è chi raccoglie i risultati; **B** è l'altro membro.

| Passo | A (coordinatore) | B |
|---|---|---|
| 0. Pacchetto del codice | prepara e condivide | – |
| 1–3. Codice, ambiente, dati | sì | sì |
| 4. Prova breve (smoke test) | sì, una volta (già fatta) | – |
| 5. Fase 1 | rho = **0.1** e rho = **0.2** | rho = **0.05** |
| 6. Consegna fase 1 | sì | sì |
| 7. Scelta di rho | sì | – |
| 8. Ricezione checkpoint fase 1 | sì | sì |
| 9. Fase 2 | blocchi **0**, **2** e **12** | blocchi **4** e **8** |
| 10. Consegna fase 2 | sì | sì |

Ogni account può avere al massimo 2 job in esecuzione contemporaneamente (e fino a 4 in coda). A lancia due run in fase 1 e tre in fase 2: la terza resta in coda (`PD`) e parte da sola appena una delle altre due finisce.

**Tempi indicativi** (misurati con la prova breve: circa 3 secondi per passo): preparazione 1 ora; download e decompressione dei dati 20–50 minuti; fase 1 circa 10–16 ore per run (rho più grande = più lenta; le run dello stesso account girano in parallelo); fase 2 circa 5–6 ore per run, circa 10–12 ore per A che ne ha tre. A questi si aggiunge l'attesa in coda, che dipende da quanti altri studenti usano il cluster.

---

## Passo 0 — Pacchetto del codice (solo A, sul PC)

Dalla cartella del progetto, sul PC:

**[PC]**
```
python segment_those_things/training/cluster/crea_pacchetto.py
```

Viene creato `sttcode.tar.gz` nella cartella del progetto. Caricatelo nella cartella condivisa del gruppo (Drive, Teams, OneDrive, ...).

Usate sempre questo script per creare il pacchetto: converte gli script nel formato che il cluster (Linux) richiede.

---

## Passo 1 — Copiare il codice sul cluster (tutti)

1. Scaricate `sttcode.tar.gz` dalla cartella condivisa sul vostro PC.
2. Copiatelo sul cluster, dalla cartella in cui l'avete scaricato:

**[PC]**
```
scp sttcode.tar.gz MATRICOLA@INDIRIZZO_DEL_CLUSTER:~/
```

3. Collegatevi al cluster:

**[PC]**
```
ssh MATRICOLA@INDIRIZZO_DEL_CLUSTER
```

4. Estraete il codice:

**[CLUSTER]**
```
mkdir -p ~/progetto
tar xzf ~/sttcode.tar.gz -C ~/progetto
cd ~/progetto
```

Se in seguito ricevete una versione aggiornata del pacchetto, ripetete questo passo: i file vengono sostituiti, i risultati in `~/progetto/runs` restano.

---

## Passo 2 — Ambiente Python (tutti, una volta)

**[CLUSTER]**
```
cd ~/progetto
module load miniconda3
bash segment_those_things/training/cluster/prepara_ambiente.sh
```

Lo script installa le **stesse identiche versioni dei pacchetti** su tutti gli account (sono elencate nel file `requisiti.txt`, copiate dall'ambiente del coordinatore): è importante, perché versioni diverse di PyTorch o della libreria che legge i JPEG potrebbero dare risultati leggermente diversi e rendere i confronti meno affidabili. Se avete già un ambiente, lo script lo porta alle versioni giuste, senza ricrearlo.

Richiede alcuni minuti e circa 6–7 GB di spazio. Verso la fine deve stampare:

```
VERSIONI OK: l'ambiente coincide con quello di riferimento.
```

e alla fine:

```
>> TUTTO OK: ambiente pronto.
```

Se invece compare `ATTENZIONE: l'ambiente differisce ...`, copiate l'elenco delle differenze e mandatelo al coordinatore prima di andare avanti. Se compare un errore, copiatelo e mandatelo al coordinatore.

---

## Passo 3 — Scaricare i dati (tutti, una volta)

Servono i pesi di STT-B (scaricati automaticamente) e due file (shard) del dataset SA-1B, circa 24 GB in tutto. Gli shard arrivano compressi e lo script li decomprime da solo, uno alla volta.

**3.1 Controllate lo spazio libero.** Lo spazio della home è di 50 GB; servono circa 36 GB liberi (mentre decomprime uno shard, lo script tiene per qualche minuto sia la versione compressa sia quella decompressa).

**[CLUSTER]**
```
lquota
```

**3.2 Procuratevi il file dei link di SA-1B.** Andate sulla pagina di download di SA-1B di Meta (cercate "Segment Anything SA-1B download"), accettate la licenza e scaricate il file di testo con i link. Poi copiatelo sul cluster con il nome `sa1b_links.txt`:

**[PC]**
```
scp NOME_DEL_FILE_SCARICATO.txt MATRICOLA@INDIRIZZO_DEL_CLUSTER:~/sa1b_links.txt
```

I link scadono dopo alcuni giorni: se il download fallisce con un errore 403, scaricate di nuovo il file dei link.

**3.3 Avviate il download.** Il download continua anche se chiudete la connessione:

**[CLUSTER]**
```
cd ~/progetto
nohup bash segment_those_things/training/cluster/scarica_dati.sh ~/sa1b_links.txt > ~/scarica.log 2>&1 &
```

**3.4 Seguite l'avanzamento** (per uscire dalla visualizzazione premete `Ctrl+C`: il download non si ferma):

**[CLUSTER]**
```
tail -f ~/scarica.log
```

Alla fine il log deve contenere, nell'ordine:

- `50 immagini lette correttamente`;
- una riga `images 50, segments ..., mismatches 0` (le maschere vengono lette correttamente);
- `>> DATI PRONTI.`

Se `mismatches` è diverso da 0, **fermatevi** e avvisate il coordinatore: la lettura del dataset va corretta prima di allenare.

Se il download si interrompe, rilanciate lo stesso comando del punto 3.3: riparte dai file mancanti.

---

## Passo 4 — Prova breve (solo A, una volta)

Prima delle run lunghe si fa una prova di circa 200 passi per controllare che tutto funzioni sulla GPU e per misurare i tempi reali.

**[CLUSTER]**
```
cd ~/progetto
bash segment_those_things/training/cluster/lancia.sh smoke
```

Controllate lo stato ogni tanto (vedi "Controllare lo stato" più sotto). Quando la run `smoke` risulta `COMPLETATA`, mandate a chi gestisce il codice l'output di questi due comandi:

**[CLUSTER]**
```
bash segment_those_things/training/cluster/stato.sh
tail -n 40 logs/train_*.out
```

In base ai tempi misurati potrebbero cambiare il numero di passi o la memoria per passo. In quel caso viene preparato un nuovo pacchetto, e tutti ripetono il passo 1 prima della fase 1.

**Non lanciate la fase 1 prima che la prova breve sia andata a buon fine.**

---

## Passo 5 — Fase 1 (tutti)

Ognuno lancia le run con i **propri** valori di rho (tabella "Chi fa cosa"):

**[CLUSTER]**
```
cd ~/progetto
# A (due run, in parallelo):
bash segment_those_things/training/cluster/lancia.sh fase1 0.1
bash segment_those_things/training/cluster/lancia.sh fase1 0.2
# B:
bash segment_those_things/training/cluster/lancia.sh fase1 0.05
```

Eseguite **solo le righe che vi riguardano**. Il comando risponde con `Submitted batch job ...` e `messa in coda`.

Potete chiudere la connessione: il job continua da solo.

**Un controllo dopo 2–3 ore.** In `stato.sh` la migliore mIoU deve salire da una valutazione all'altra (all'inizio vale circa 0,03). Se dopo 3 ore è ancora intorno a quel valore, avvisate il coordinatore prima di lasciare andare avanti la run.

### Controllare lo stato

**[CLUSTER]**
```
cd ~/progetto
bash segment_those_things/training/cluster/stato.sh
```

Mostra:

- i job in coda (`PD` = in attesa di una GPU, `R` = in esecuzione);
- per ogni run: passi fatti/totali, `COMPLETATA` oppure `da rilanciare / in corso`, la migliore mIoU finora e i secondi per passo.

### Se la run non è finita ma non c'è nessun job in coda

Il job si ferma da solo dopo circa 23 ore per il limite del cluster, oppure può essere stato interrotto. In questo caso **rilanciate esattamente lo stesso comando**: la run riprende dall'ultimo salvataggio, senza perdere il lavoro fatto.

Lo script si rifiuta di lanciare una run già in coda o già completata, quindi rilanciare per sbaglio non fa danni.

---

## Passo 6 — Consegna dei risultati della fase 1 (tutti)

Quando **tutte** le vostre run della fase 1 sono `COMPLETATA`:

**[CLUSTER]**
```
cd ~/progetto
bash segment_those_things/training/cluster/consegna.sh fase1
```

Lo script crea `~/consegna_fase1_MATRICOLA.tar.gz` (pochi MB) e stampa il comando per scaricarlo. Sul PC:

**[PC]**
```
scp MATRICOLA@INDIRIZZO_DEL_CLUSTER:~/consegna_fase1_MATRICOLA.tar.gz .
```

Caricate il file nella cartella condivisa del gruppo.

---

## Passo 7 — Scelta di rho (solo A, sul PC)

1. Scaricate le due consegne della fase 1 (la vostra e quella di B) nella cartella `consegne/` del progetto (accanto a `segment_those_things/`; createla se non c'è).
2. Aprite il notebook `segment_those_things/training/risultati_finetuning.ipynb` ed eseguite tutte le celle.
3. Il notebook mostra la tabella della fase 1 e scrive il **rho scelto** (quello con la mIoU di validazione più alta) e il percorso di un file `best.pt`.
4. Copiate quel file, rinominatelo **`fase1_best.pt`** e caricatelo nella cartella condivisa.

---

## Passo 8 — Ricevere il checkpoint della fase 1 (tutti)

Scaricate `fase1_best.pt` dalla cartella condivisa e copiatelo sul cluster, **esattamente con questo nome e in questa cartella**:

**[PC]**
```
scp fase1_best.pt MATRICOLA@INDIRIZZO_DEL_CLUSTER:~/stt_data/fase1_best.pt
```

Tutti devono usare lo stesso file: è il punto di partenza comune della fase 2. Il valore di rho è salvato al suo interno, non va indicato.

---

## Passo 9 — Fase 2 (tutti)

Ognuno lancia le proprie run (tabella "Chi fa cosa"):

**[CLUSTER]**
```
cd ~/progetto
# A (tre run: la terza resta in coda e parte quando si libera un posto):
bash segment_those_things/training/cluster/lancia.sh fase2 0
bash segment_those_things/training/cluster/lancia.sh fase2 2
bash segment_those_things/training/cluster/lancia.sh fase2 12
# B:
bash segment_those_things/training/cluster/lancia.sh fase2 4
bash segment_those_things/training/cluster/lancia.sh fase2 8
```

Lo stato si controlla e le run si rilanciano esattamente come nella fase 1. La run in attesa del suo turno compare in `stato.sh` come `PD` con motivo `QOSMaxJobsPerUserLimit` (o simile): è normale.

---

## Passo 10 — Consegna della fase 2 e risultati finali

Quando **tutte** le vostre run della fase 2 sono `COMPLETATA`:

**[CLUSTER]**
```
cd ~/progetto
bash segment_those_things/training/cluster/consegna.sh fase2
```

Scaricate il file sul PC come al passo 6 e caricatelo nella cartella condivisa. Questa consegna è più grande (fino a qualche centinaio di MB), perché contiene anche i blocchi dell'encoder adattati.

**A** mette tutte le consegne in `consegne/` e riesegue il notebook: produce tutte le curve e le tabelle, salvate in `figure_finetuning/`.

---

## Passo 11 — Pulizia (dopo la conferma di A)

Quando il coordinatore conferma di avere tutto, liberate lo spazio occupato dai dati:

**[CLUSTER]**
```
rm -f ~/stt_data/sa_*.tar ~/stt_data/sa_*.tar.index.json
```

---

## Problemi comuni

| Cosa vedete | Cosa fare |
|---|---|
| Il job resta a lungo in `PD` | È in coda in attesa di una GPU libera: è normale, aspettate. |
| `stato.sh` dice `da rilanciare / in corso` e nessun job in coda | Rilanciate lo stesso comando di `lancia.sh`. |
| `ERRORE: manca ...` | Il messaggio dice quale file manca: rifate il passo indicato (dati: passo 3; checkpoint: passo 8). |
| `Disk quota exceeded` | Controllate con `lquota`; cancellate file inutili, ad esempio `~/sttcode.tar.gz` e vecchie consegne in `~/`. |
| `passi_saltati_OOM` maggiore di 0 | Qualche passo troppo grande per la GPU è stato saltato. Pochi (meno di 10) non sono un problema; molti vanno segnalati al coordinatore. |
| `bad interpreter` o `$'\r': command not found` | Il pacchetto non è stato creato con `crea_pacchetto.py`: chiedete al coordinatore di rifarlo (passo 0). |
| `... is compressed: the reader needs an uncompressed tar` | Uno shard non è stato decompresso: rilanciate `scarica_dati.sh` (passo 3.3), decomprime ciò che manca. |
| Errore 403 durante il download | I link di SA-1B sono scaduti: riscaricate il file dei link (passo 3.2). |
| Avete chiuso il terminale durante il training o il download | Nessun problema: continuano da soli. |

### Comandi utili

**[CLUSTER]**
```
squeue --me                        # i vostri job
scancel NUMERO_JOB                 # annulla un job (solo se necessario)
tail -n 40 logs/train_NUMERO_JOB.out   # le ultime righe del log di un job
```

### Da non fare

- Non modificate i file in `segment_those_things/` o `config_esperimento.sh`: le impostazioni devono essere identiche sui due account, altrimenti i risultati non sono confrontabili.
- Non cancellate `~/progetto/runs` prima di aver consegnato.
- Non lanciate run diverse da quelle assegnate nella tabella "Chi fa cosa".
