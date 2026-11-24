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

Si confrontano due varianti del modello: **L4-MLP** (la fa A) e **L0**, il modello di partenza (la fa B). Il **coordinatore** (A) è chi raccoglie i risultati; **B** è l'altro membro.

| Passo | A (coordinatore, L4-MLP) | B (L0) |
|---|---|---|
| 0. Pacchetto del codice | prepara e condivide (uno per variante) | – |
| 1–3. Codice, ambiente, dati | sì | sì |
| 4. Prova breve (smoke test) | già fatta | – |
| 5. Tre run di rho | rho 0.05, 0.1, 0.2 con L4-MLP | rho 0.05, 0.1, 0.2 con L0 |
| 6. Consegna e scelta di rho | sì | sì (consegna) |
| 7. Run lunga | sul rho migliore di L4-MLP | sul rho migliore di L0 |

Ogni account può avere al massimo 2 job in esecuzione contemporaneamente (e fino a 4 in coda). Delle tre run di rho, la terza resta in coda (`PD`) e parte da sola appena una delle altre due finisce.

**Tempi indicativi**: preparazione 1 ora; download e decompressione dei dati 20–50 minuti; ogni run di rho (12000 passi con al massimo 16 prompt) circa 7 ore; la run lunga (150000 passi) circa 4 giorni, in job da 24 ore concatenati. A questi si aggiunge l'attesa in coda, che dipende da quanti altri studenti usano il cluster.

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

In base ai tempi misurati potrebbero cambiare il numero di passi o la memoria per passo. In quel caso viene preparato un nuovo pacchetto, e tutti ripetono il passo 1 prima delle run di rho.

**Non lanciate le run di rho prima che la prova breve sia andata a buon fine.**

---

## Passo 5 — Tre run di rho (tutti)

Ogni run dura circa 7 ore (12000 passi, al massimo 16 prompt in allenamento e in validazione, a partire dai pesi di STT). Si lanciano tutte e tre insieme: due partono subito e la terza parte da sola quando si libera un posto. **Non cambiate nessun parametro.**

**[CLUSTER]**
```
cd ~/progetto
# L4-MLP (A), con il pacchetto sttcode_l4mlp.tar.gz:
VALK=16 PASSI=12000 bash segment_those_things/training/cluster/lancia.sh prova l4mlp 0.1 1e-5 16
VALK=16 PASSI=12000 bash segment_those_things/training/cluster/lancia.sh prova l4mlp 0.05 1e-5 16
VALK=16 PASSI=12000 bash segment_those_things/training/cluster/lancia.sh prova l4mlp 0.2 1e-5 16
# L0 (B), con il pacchetto sttcode_main_L0.tar.gz: stessi comandi con `entrambi` al posto di `l4mlp`
```

Eseguite **solo le righe che vi riguardano**. Ogni comando risponde con `Submitted batch job ...`. Potete chiudere la connessione: i job continuano da soli.

### Controllare lo stato

**[CLUSTER]**
```
cd ~/progetto
bash segment_those_things/training/cluster/stato.sh
```

Mostra:

- i job in coda (`PD` = in attesa di una GPU, `R` = in esecuzione);
- per ogni run: passi fatti/totali, `COMPLETATA` oppure `da rilanciare / in corso`, la migliore mIoU finora e i secondi per passo.

Per confrontare le curve dei tre rho:

```
~/envs/exp2/bin/python segment_those_things/training/code/compare_runs.py --rho --up-to 12000
```

### Se la run non è finita ma non c'è nessun job in coda

Il job si ferma da solo dopo circa 23 ore per il limite del cluster, oppure può essere stato interrotto. In questo caso **rilanciate esattamente lo stesso comando**: la run riprende dall'ultimo salvataggio, senza perdere il lavoro fatto.

Lo script si rifiuta di lanciare una run già in coda o già completata, quindi rilanciare per sbaglio non fa danni.

---

## Passo 6 — Consegna e scelta di rho (tutti, poi il coordinatore sul PC)

Quando le tre run sono `COMPLETATA` (se una si ferma per il limite di tempo, rilanciate lo stesso comando), ognuno fa la diagnostica delle sue tre run e impacchetta le metriche.

**[CLUSTER]**
```
cd ~/progetto
mkdir -p ~/diag_rho
srun --partition=stud --qos=stud --gres=gpu:4g.40gb:1 --cpus-per-task=4 --time=01:30:00 --export=ALL \
  bash -c 'for r in 0.05 0.1 0.2; do echo "=== rho $r ==="; $HOME/envs/exp2/bin/python -m segment_those_things.training.code.diagnostics runs/prova_NOME_rho${r}_k16 --checkpoint last.pt --images 500 | tee $HOME/diag_rho/NOME_rho${r}.txt; done'
bash segment_those_things/training/cluster/pack_rho.sh
tar czf ~/dati_rho.tar.gz -C ~ rho_metrics_$(whoami).tar.gz diag_rho
```

Sostituite `NOME` con `l4mlp` (L4-MLP) o `entrambi` (L0). Il file `~/dati_rho.tar.gz` si scarica con `scp` e si manda al coordinatore, che lo mette (insieme a quello di B, decompresso) nella cartella `rho_data/` del progetto e apre il notebook `segment_those_things/training/rho_results.ipynb`: mostra le curve, le tabelle per numero di prompt e il rho migliore di ciascuna variante, e salva le figure in `rho_figures/`.

---

## Passo 7 — Run lunga (tutti, sul rho scelto)

La run lunga riprende **dalla stessa cartella** del rho migliore (12000 passi già fatti) e arriva a 150000 passi, in job da 24 ore concatenati. Prima controllate di avere almeno 10 GB liberi (`du -sh ~`).

**[CLUSTER]**
```
cd ~/progetto
VALK=16 KEEP=25000 LUNGA=1 CATENA=5 PASSI=150000 bash segment_those_things/training/cluster/lancia.sh prova NOME RHO 1e-5 16
```

Con `NOME` = `l4mlp` o `entrambi` e `RHO` il valore scelto. `KEEP=25000` tiene una copia dei pesi ogni 25000 passi, per fare diagnostiche a punti precisi; `CATENA=5` mette in coda cinque job uno dopo l'altro (quelli che avanzano finiscono subito).

---

## Problemi comuni

| Cosa vedete | Cosa fare |
|---|---|
| Il job resta a lungo in `PD` | È in coda in attesa di una GPU libera: è normale, aspettate. |
| `stato.sh` dice `da rilanciare / in corso` e nessun job in coda | Rilanciate lo stesso comando di `lancia.sh`. |
| `ERRORE: manca ...` | Il messaggio dice quale file manca: rifate il passo indicato (per esempio i dati: passo 3). |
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
- Non cancellate `~/progetto/runs`: le run lunghe riprendono dai checkpoint che contiene.
- Non lanciate run diverse da quelle assegnate nella tabella "Chi fa cosa".
