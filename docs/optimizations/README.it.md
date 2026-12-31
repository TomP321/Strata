# Come abbiamo ottimizzato DeepSeek-V4.1-Flash-1214 Abliterated

[English](README.md) · [Hardware](../hardware/README.it.md) · [Installazione](../INSTALL.md) · [Configurazione](../../terminal/recipe/deepseek-1214.json) · [Mappa degli esperti](../lang/ESPERTI.it.md)

[Esperti](#come-abbiamo-scelto-gli-esperti) · [Memoria](#come-teniamo-i-pesi-selezionati-sulle-schede) · [Routing](#come-far-partire-prima-la-cpu) · [DSpark](#come-verificare-i-token-proposti) · [Prefill](#come-leggere-un-prompt-nuovo) · [Attenzione](#come-scrivere-direttamente-gli-indici-di-attenzione) · [Proiezione finale](#come-riorganizzare-la-proiezione-finale) · [Ripresa](#come-riprendere-una-sessione-di-programmazione) · [Verifiche](#come-verificare-una-modifica)

Vogliamo preservare il più possibile la qualità per lo sviluppo di backend Python, la cybersecurity
e la creazione di modelli AI. Gran parte del modello usa i formati più compatti di Mix-128G.
Riserviamo più memoria agli esperti che intervengono spesso in questi compiti e alle due tabelle
Engram originali. Il server esegue un solo modello in una sessione. La [guida all’hardware](../hardware/README.it.md)
riporta la memoria occupata dopo il caricamento.

## Come abbiamo scelto gli esperti

Ogni esperto ha un layer e un ID. Conserviamo tutti i 384 ID di ogni layer. Il router F32 ne sceglie
sei per token. In ogni layer lavora anche un esperto condiviso. Strata mantiene il router e l’ordine
in cui si sommano i sei contributi.

Per **tutti i 40 esperti condivisi** abbiamo preso gate, up e down da Mix-256G. Le tre matrici erano
Q5_K e ora usano Q6_K, Q8_0 e Q6_K. Dalla stessa revisione di OrcaRouter abbiamo preso anche le tre
matrici di **398 esperti instradati**. Gli altri 14.962 conservano i pesi di Mix-128G.

1. Per i primi 320 ID abbiamo registrato le scelte del router su richieste in italiano da OpenCode
   e su codice. I campioni riguardavano Django, FastAPI, TensorFlow, PyTorch, Python, controllo
   degli accessi, italiano e Blender. Abbiamo escluso il prefisso comune e riservato spazio su entrambe le schede.
2. Abbiamo esaminato altre 224 richieste con OpenCode a livello Max. Di queste, 144 riguardavano lo
   sviluppo di modelli, 64 la sicurezza e 16 Python in generale. Abbiamo contato il testo della domanda
   e le prime 128 posizioni di generazione, escludendo il prompt di sistema e le proposte scartate da
   DSpark. Abbiamo dato lo stesso peso alle due fasi e fatto la media delle frequenze sulle domande.
3. Abbiamo diviso le domande in due serie da 112. Per ogni ambito abbiamo confrontato la frequenza
   di selezione con la più alta fra i due gruppi di controllo. Abbiamo cercato gli ID ancora in Mix-128G
   fra i primi 12 in entrambe le serie. Sui 32 scenari con domande abbinate di riconoscimento delle
   minacce e difesa abbiamo trovato 10 ID.
4. Per lo sviluppo AI abbiamo letto anche 36 funzioni Python. Ogni terna usava la stessa libreria per
   un LLM, un’altra architettura e un calcolo numerico di controllo. Nove terne usavano PyTorch e tre
   TensorFlow. Abbiamo tenuto 11 ID con una frequenza media più alta nel codice dei modelli in almeno
   otto terne e una differenza media positiva sia nelle terne pari sia in quelle dispari.
5. Abbiamo registrato due revisioni locali di codice Python con OpenCode. Tra gli ID ancora in Mix-128G
   abbiamo considerato quelli con tutte e tre le matrici in MXFP4 in Mix-256G. Per ogni revisione abbiamo
   misurato quante volte il router sceglieva ciascun ID, in percentuale sulle posizioni nuove in ingresso
   e su quelle accettate in generazione. Abbiamo tenuto gli ID che raggiungevano il 10% in generazione
   in entrambe le revisioni o il 10% nella media delle due fasi in entrambe. Sono 51 ID nei layer 24–30
   e 32. Abbiamo copiato le 153 matrici direttamente da Mix-256G.
6. Abbiamo confrontato le due revisioni con due richieste della stessa sessione per scrivere un
   Transformer in Python. La prima richiesta è stata interrotta. Per ciascuna delle quattro tracce
   abbiamo contato le posizioni in generazione, escludendo riletture e proposte scartate. Dopo aver
   visto i conteggi abbiamo scelto una soglia del 30%. Sei ID ancora in Mix-128G la raggiungevano in
   tutte le tracce. Le 18 matrici occupano 79.349.760 byte in Mix-256G. Cinque ID sono su CUDA 0 e
   uno su CUDA 1.

Le domande di sviluppo coprono pre-training, post-training, fine-tuning, implementazione e inferenza.
La frequenza ci dice dove il modello usa un peso. Da sola non permette di stimare quanto cambi la
qualità delle risposte. La [mappa](../lang/ESPERTI.it.md) indica i quattro gruppi. Uno stesso ID può
intervenire su argomenti diversi.

## Come teniamo i pesi selezionati sulle schede

Il [Terminale](../../terminal/tools/strata_weights.py) legge 1.314 intervalli di byte, tre per esperto.
Controlla lo SHA-256 di ogni matrice e quello del file completo da 7.393.072.832 byte. Un download
interrotto può riprendere da una singola matrice. Il [motore](../../engine/src/dsv41/ds4_direct_gguf.cpp)
verifica l’origine, la struttura e l’impronta del file prima di usarlo. Le quattro parti GGUF sul disco
restano intatte.

Il motore mantiene **170 esperti instradati fissi su CUDA 0 e 228 su CUDA 1**. Li esclude dalla rotazione
della cache e dallo spazio di lavoro del prefill. I kernel CUDA usano i formati di pesi e attivazioni
previsti per ogni matrice. La [tabella dei layer](../../terminal/recipe/layers.csv) riporta i tre formati.

Le tabelle Engram originali di DeepSeek usano valori E4M3 con un fattore di scala E8M0 ogni 32 valori.
Dodici thread leggono dall’NVMe le righe necessarie ai layer 1 e 14. Il proiettore, le proiezioni gate
e key/value di Engram, il tokenizer e il router restano quelli di OrcaRouter.

Un profilo in sola lettura classifica i pesi per stabilire dove collocarli. Abbiamo ricavato i
[punteggi degli esperti](../../terminal/recipe/expert-scores.json) da 16 prompt di calibrazione in italiano. I
prompt riguardano italiano, Python, Django, FastAPI, Blender e mesh.

Il profilo ha 43 righe di 384 valori uint32 little-endian. Le ultime tre righe appartengono a DSpark. Ciascuna ha
128 voci e un riempimento fino a 384.

I punteggi aiutano a decidere la posizione iniziale dei pesi in memoria. È comunque il router a scegliere gli
esperti per ogni token.

La [cache del motore](../../engine/src/dsv41/ds4_model.cu) tiene copie recenti degli esperti in RAM. Un layer
principale con almeno otto posti ne può usare fino a 28 per le copie recenti, al massimo la metà dei posti
che restano dopo averne riservato uno di scorta. L'esperto deve essere usato due volte in otto passi.
Ogni layer può avviare due copie per passo. Per ciascun blocco di DSpark teniamo otto esperti e un posto
di scorta sulla prima scheda.

### Come carichiamo gli esperti all’avvio

Le matrici gate, up e down di uno stesso esperto possono essere lontane tra loro nel file GGUF.
Su una sola macchina Linux con un unico gruppo di copia NUMA, otto thread caricano gli esperti
destinati alle GPU e poi quelli della CPU. Per le copie della CPU, Strata assegna prima i posti
in RAM e legge le matrici nell’ordine in cui compaiono nei file. I pesi e la loro posizione in
memoria restano gli stessi.

Il [lettore](../../engine/src/dsv41/ds4_os.hpp) usa la cache del sistema per le matrici già in RAM
e prova a leggere le altre con `O_DIRECT`. Se il file system non supporta la lettura diretta o
se la lettura fallisce, Strata usa il percorso ordinario.

Nella configurazione a un nodo NUMA, Strata chiede a Linux di leggere in anticipo 32 MiB in blocchi
da 128 KiB durante la [verifica dei pesi selezionati](../../engine/src/dsv41/ds4_direct_gguf.cpp)
e il caricamento dei tensori densi e degli embedding dei token. Prima di applicare qualsiasi
sostituzione controlla lo SHA-256 dell’intero file. Con `DS4_COPY_DIRECT=0` si disattiva la lettura
anticipata e si ripristinano l’ordine precedente e i dodici lettori sulla singola macchina.

In modalità combinata ogni macchina legge i propri layer dal disco locale. Se il primo stadio
ha un unico gruppo di copia NUMA e `DS4_COPY_PIN=1`, la stessa finestra di lettura anticipata
copre i pesi densi, le scale Engram e le pagine mappate prima che CUDA le registri.
Per gli esperti caricati sulla GPU dai file GGUF di base, Strata richiede insieme le tre
matrici. Con `DS4_COPY_DIRECT=0` si disattiva la lettura anticipata. Il server mantiene la
copia a due gruppi.

Abbiamo misurato l’avvio su una sola macchina, lo [Xeon con SSD PNY CS1030](../hardware/README.it.md#avvio-a-freddo-su-uno-xeon).
Prima di ogni avvio, `fincore` ha riportato zero pagine in cache per tutti e nove i file del modello.
Il motore ha copiato in RAM 14.279 esperti della CPU (104,9 GB). Il tempo totale va dall’avvio del
servizio alla risposta `loaded: true` di `/health` e comprende la copia e la preparazione del prefill.

| Avvio a freddo | Copia in RAM | Tempo totale |
| --- | ---: | ---: |
| Ordine precedente, letture ordinarie | 426,7 s | 482,77 s |
| Ordine dei file, prima prova | 68,1 s | 110,15 s |
| Ordine dei file, seconda prova | 84,2 s | 125,13 s |

Nelle due prove in ordine di file il disco ha letto 127,25 GB per avvio. Quasi tutta la differenza
di tempo tra le due prove è nella copia in RAM. I tempi dipendono dal disco ed escludono
l’elaborazione del prompt e la generazione della risposta.

## Come far partire prima la CPU

Durante il decode e nelle finestre di verifica brevi, Strata può eseguire il routing prima di preparare la
combinazione finale dei risultati degli esperti. I 12 worker della CPU possono iniziare a elaborare i propri esperti
mentre CUDA è ancora al lavoro. Le due parti si sovrappongono finché i risultati non vengono combinati.

Il [kernel AVX2 per IQ1_S](../../engine/src/quant/x86/iq1_s_avx2.cpp) riutilizza gli stessi indici di tabella quando
più token richiedono le stesse righe degli esperti. Mantiene l'ordine originale delle addizioni. Solo questa unità
viene compilata con `-mtune=znver1`, che ne pianifica le istruzioni per Zen.

## Come verificare i token proposti

DSpark è un
[predittore MXFP4](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF#speculative-decoding)
separato, realizzato da ISTA-DASLab per il checkpoint 1214 standard. Propone fino a cinque token alla volta e in
ogni blocco usa tre dei 128 esperti.

Il predittore può fermarsi quando il prodotto delle confidenze scende sotto 0,50. Strata verifica le proposte con il
modello principale. Una proposta più lunga può sprecare lavoro se il verificatore ne rifiuta il primo token. Una
soglia più alta riduce il lavoro su posizioni poco probabili. Può anche accorciare una sequenza che il modello
avrebbe accettato.

## Come leggere un prompt nuovo

I prompt con almeno 192 token nuovi usano il prefill a blocchi. Strata legge fino a 8.192 token per
blocco con quattro lettori per GPU.

Strata usa il bus PCI per individuare le CPU locali a ciascuna scheda. Quando è possibile i lettori vengono eseguiti
su quelle CPU. Altrimenti seguono l'affinità del processo.

Strata sceglie il percorso in base alla parte che deve leggere. Una breve modifica verso la fine di una
conversazione lunga può seguire il percorso per finestre di 16 token anche se l'intera cronologia è molto lunga.

Con `DS4_LOCAL_PREFILL_PAIR=1` entrambe le RTX 4060 Ti possono lavorare sullo stesso layer. Prima che il
primo blocco arrivi al layer 20, la seconda scheda aiuta la prima. Dopo aver inviato l'ultimo blocco,
la prima può aiutare la seconda. Nel mezzo le schede lavorano su blocchi diversi come di consueto.

La scheda che gestisce il layer affida all'altra interi gruppi di esperti. Ciascuna usa il proprio
collegamento PCIe per leggere i pesi dalla RAM. La seconda GPU restituisce le righe FP32 usando un
buffer libero già previsto per lo scambio dei blocchi. La scheda che gestisce il layer le somma
nell'ordine originale. I sei esperti scelti per token e i confini dei gruppi restano gli stessi.
Se all'altra GPU serve un peso su disco, la scheda che gestisce il layer lo esegue per intero.

Con questa impostazione i kernel di prefill possono anche riutilizzare le copie FP16 delle attivazioni
e delle matrici di proiezione. Sui contesti lunghi un thread calcola i punteggi per due chiavi
dell'indice. I kernel per gli esperti con poche righe continuano a partire dalle attivazioni FP32.

La [configurazione](../../terminal/recipe/deepseek-1214.json) attiva questa modalità per le due schede.
Per tornare alle impostazioni precedenti, imposta `DS4_LOCAL_PREFILL_PAIR` a `"0"` e `DS4_READERS`
a `"8"` nel file e riavvia Strata. Senza la prima variabile il motore lascia la modalità disattivata.

### Lettura delle righe Engram da NVMe

Su Linux con un gruppo di copia NUMA, durante il prefill su una macchina il
[lettore](../../engine/src/dsv41/ds4_engram_io.hpp) ordina per posizione nel file i gruppi di
almeno 1.024 righe MXFP8 mancanti. Ogni thread chiede a Linux di leggere in anticipo fino a
32 righe e le relative scale, poi verifica ogni lettura. Il lettore conserva gli indici
originali per le ripetizioni e per l’inserimento in cache. Con `DS4_EG_PREFETCH=0` si disattivano
l’ordinamento e la lettura anticipata. Nel decode l’ordine resta invariato.

Abbiamo ripetuto le stesse richieste sullo Xeon con il PNY CS1030, partendo ogni volta con
i nove file del modello fuori dalla cache. Dopo la [prova di ripresa con immagini](../../terminal/tools/check_resume.py)
abbiamo inviato tre prompt sintetici nell’ordine indicato. Nessuno dei tre ha riutilizzato
token del prefisso. Le risposte sono state identiche nelle due prove. I tempi riguardano il solo prefill.

| Prompt | Ordine originale | Ordine dei file con lettura anticipata |
|---|---:|---:|
| 1.000 token, codice | 42,91 s | 8,18 s |
| 1.000 token, parole e numeri | 42,47 s | 7,85 s |
| 8.192 token, codice | 162,07 s | 29,78 s |

Sul prompt lungo i due layer Engram hanno atteso i dati per 141,03 s nella prima prova
e 8,66 s nella seconda. Sono misure singole su un disco con latenza variabile.

### Tempi di prefill sulle due RTX 4060 Ti

Il 29 dicembre 2026 abbiamo eseguito gli stessi 13 prompt quattro volte in ordine A–B–B–A. A usava
il motore installato con i [sorgenti precedenti](https://github.com/TomP321/Strata/tree/4d6946db0e4998838f839283220eeaf5b46dbe05/engine/src)
e otto lettori per scheda. B usava il [nuovo motore](https://github.com/TomP321/Strata/commit/632ce12b8f19e18cddf9009b363407969adca0a8)
con il lavoro condiviso e quattro lettori per scheda. Abbiamo usato il Threadripper 1920X, 128 GiB di
RAM, due schede da 16 GiB su PCIe 3.0 ×8, Ubuntu 26.04.1, driver 580.196.11 e CUDA 13.0.88.

A ogni avvio abbiamo caricato il modello, eseguito un prompt di riscaldamento e poi letto 29.179 token
nuovi. Abbiamo mantenuto la cache degli esperti recenti e disattivato il riuso del prefisso. La tabella
riporta i tempi medi di prefill dopo il riscaldamento. La velocità è il totale dei token nuovi diviso
per il tempo di prefill complessivo.

| Token nuovi | Secondi A | Secondi B | Token/s A | Token/s B |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 3,91 | 4,20 | 32,7 | 30,5 |
| 192 | 5,49 | 3,13 | 35,0 | 61,3 |
| 384 | 7,62 | 4,59 | 50,4 | 83,6 |
| 512 | 8,33 | 5,08 | 61,5 | 100,8 |
| 681 | 9,64 | 5,94 | 70,6 | 114,7 |
| 1.024 | 11,09 | 6,89 | 92,3 | 148,5 |
| 2.048 | 14,40 | 9,44 | 142,3 | 217,1 |
| 4.096 | 20,90 | 13,95 | 196,0 | 293,7 |
| 8.192 | 31,94 | 22,32 | 256,5 | 367,1 |
| 9.000 | 33,30 | 23,99 | 270,3 | 375,2 |

Sui 13 prompt, comprese tre richieste OpenCode, il prefill è passato da **162,4 a 243,5 token/s**.
Il caso da 128 token ha richiesto 0,29 s in più sul percorso a finestre. Sui prompt OpenCode da
942, 1.018 e 962 token l'attesa media del primo token al motore è scesa da 11,01 a 6,77 s. Con
DSpark, temperatura zero e 192 token generati per richiesta, il decode è passato da **21,81 a
20,94 token/s**. Il tempo medio per la richiesta completa è sceso da 19,82 a 15,94 s. Con la cache
degli esperti recenti attiva, le sequenze generate variano tra gli avvii di ciascun motore.

## Come scrivere direttamente gli indici di attenzione

Le proiezioni di attenzione restano sulla scheda che ospita il layer.

A volte l'attenzione mantiene tutte le posizioni, quindi non c'è nulla da selezionare. In quel caso Strata scrive
direttamente gli indici per ogni tratto di uguale lunghezza. Questo vale per le finestre di verifica fino a sei
token, comprese quelle ai confini di compressione.

## Come riorganizzare la proiezione finale

La proiezione finale è una matrice 5.120 × 129.280 in Q6_K. Strata riorganizza solo la copia di `output.weight`
sulla GPU. Lo shard su disco non cambia. Il [nuovo layout](../../engine/src/dsv41/ds4_q6_head.cuh) permette a CUDA
di eseguire letture coalescenti.

Abbiamo cronometrato la sola proiezione sulla GPU 1.

| Colonne | Layout precedente | Nuovo layout |
| --- | --- | --- |
| Cinque | 2,999 ms | 2,027 ms |
| Una | 1,998 ms | Invariato |

Questi tempi riguardano solo la proiezione di output. La proiezione viene eseguita sulla stessa GPU per la
generazione delle bozze e per la verifica.

## Come riprendere una sessione di programmazione

I checkpoint della cache conservano il prefisso comune di una conversazione. Si può interrompere una risposta,
modificare il testo e continuare. Strata riutilizza la parte che corrisponde ancora e legge il resto come token
nuovi.

Un'immagine può restare in quel prefisso solo quando coincidono sia il contenuto sia la posizione.

Un riavvio cancella tutti i checkpoint. Il prompt successivo viene quindi letto dall'inizio, anche in una vecchia
conversazione.

## Una sessione su quattro schede

Il [server in modalità combinata](../INSTALL.md#run-one-session-on-two-machines) divide i 40
layer all’ingresso del layer 20. Le due macchine hanno gli stessi file. Ognuna carica
la propria parte del modello.

| Macchina | CUDA 0 | CUDA 1 |
|---|---|---|
| Primo stadio | Layer 0–9 | Layer 10–19 |
| Server | Layer 20–29 | Layer 30–39 |

Il layer 20 ha le proprie chiavi compresse, il proprio indice e il proprio insieme di candidati.
Per ogni posizione il primo stadio invia quattro vettori di 5.120 valori F32 e otto coefficienti
di mescolamento, in tutto 81.952 byte. Ciascuno stadio conserva le righe KV dei propri layer.
Il [collegamento](../../engine/src/dsv41/ds4_stage.cpp) usa l’ingresso e l’uscita standard di
un unico processo SSH. A ogni passaggio verifica la posizione e il numero di sequenza.

Durante il prefill il primo stadio può elaborare il blocco successivo mentre la rete
trasferisce quello precedente e il server ne elabora uno già ricevuto. Il collegamento
comprime gli esponenti più comuni dei valori F32 e conserva ogni bit, inclusi segno e
mantissa. La divisione riguarda solo i token nuovi. Con il buffer predefinito, 1.000 token
formano due blocchi da 500 e 8.192 ne formano quattro da 2.048. Le righe in più vanno
ai primi blocchi. Il primo stadio chiede al server i codici Engram mancanti per i layer
1 e 14 mentre le schede sono occupate. Applica i gate di Engram sulle proprie GPU.

La CPU può elaborare gli esperti con poche righe in parallelo alle due GPU
locali. Il [codice AVX2](../../engine/src/quant/x86/iq1_s_pack_avx2.cpp) prepara in RAM
una copia dei pesi IQ1 usati più spesso. Le GPU continuano a leggere i blocchi originali.
Il server somma i sei risultati nell’ordine scelto dal router, indipendentemente da quando arrivano.

Con un nodo NUMA il motore può registrare in sola lettura le pagine dei pesi per il
trasferimento diretto alle GPU. Con due nodi divide ogni matrice per righe. Le copie
facoltative per la CPU e le scale Engram condividono un unico limite di memoria.
Il motore sottrae le pagine bloccate che Linux conta ancora come disponibili, lascia
24 GiB per le altre allocazioni e riduce o evita le copie se lo spazio scarseggia.

DSpark legge gli stati in ingresso ai layer 37, 38 e 39. Il server tiene il predittore di bozze, verifica
le proposte e comunica al primo stadio quante posizioni conservare. Ogni layer continua a
scegliere sei dei suoi 384 esperti. L’altra scheda della stessa macchina può calcolare l’esperto
condiviso mentre la scheda del layer e la CPU elaborano i sei scelti. I due stadi conservano
in memoria gli stessi punti di ripresa. Il salvataggio su disco di una sessione parziale è disattivato.

Durante il decode il server invia il token già noto mentre DSpark prepara le proposte
successive. La [configurazione combinata](../../terminal/recipe/combined-1214.json) imposta
`DS4_STAGE_DECODE_EG=1` sul server. Il server legge le righe Engram del token noto durante
la preparazione delle proposte, poi invia le righe dei token proposti. Se c’è spazio, ciascuna
macchina riserva memoria per le due tabelle delle scale (5,72 GiB in totale per macchina)
prima di preparare le copie degli esperti per la CPU. Se il primo stadio è più veloce nelle
letture casuali, imposta `DS4_STAGE_DECODE_EG` a `"0"` nello stesso file su entrambe le
macchine e riavvia la coppia.

Le schede possono elaborare posizioni diverse in contemporanea. Se una
proposta viene rifiutata, il server termina la lettura delle risposte del primo stadio
ed entrambi gli stadi ripristinano la finestra e lo stato dell’attenzione compressa
fino all’ultima posizione accettata.

A parità di pesi, blocchi del prompt e disposizione degli esperti, controlliamo i token e
i logits FP32 usati per accettare o rifiutare le proposte. La dimensione dei blocchi e lo
stato della cache possono cambiare i kernel di calcolo e quindi gli arrotondamenti.
Per una singola risposta misuriamo il tempo tra il primo e l’ultimo token e dividiamo il numero
dei token successivi al primo per quel tempo. Riportiamo a parte l’attesa del primo token.
I prompt lunghi trasferiscono più dati sulla rete. La velocità di decode dipende anche da quante
proposte accetta il modello principale.

Abbiamo misurato tre risposte in streaming con lo Xeon come primo stadio e il Threadripper
come server. Entrambe le [macchine](../hardware/README.it.md) avevano due RTX 4060 Ti
da 16 GiB. Abbiamo inviato dal server una richiesta alla volta, con temperatura zero e
ragionamento disattivato. Ogni prompt conteneva dati sintetici e ha generato 384 token
senza riutilizzare il prefisso. L’attesa del primo testo include il prefill. La velocità
di decode è calcolata sui 383 token successivi.

| Richiesta | Token in ingresso | Primo testo | Decode (token/s) | Proposte accettate / offerte |
|---|---:|---:|---:|---:|
| Inventario in Python | 1.001 | 2,54 s | 51,2 | 303 / 331 |
| Database a grafo in italiano | 1.000 | 2,41 s | 35,7 | 167 / 206 |
| Coda circolare in C++ | 1.001 | 2,44 s | 45,7 | 301 / 344 |

## Come verificare una modifica

Ogni percorso riscritto ha una verifica dedicata.

| Modifica | Che cosa abbiamo verificato |
| --- | --- |
| Indici di attenzione diretti | 9.281.561 indici su ciascuna GPU |
| Batch IQ1_S | 6.236.160 valori FP32 bit per bit |
| Proiezione finale | 9.308.160 output bit per bit su ciascuna GPU |
| Inversione del layout della proiezione | Recuperati tutti i 542.976.000 byte |
| [Lavoro condiviso tra le schede](../../engine/tests/dsv41/ds4_flow_test.cpp) | 3.048.296 suddivisioni e 16 prove di copia dalla RAM |
| [Lettura delle matrici su Linux](../../engine/tests/dsv41/ds4_flow_test.cpp) | Offset non allineati, letture incomplete, matrici in cache e ritorno alla lettura ordinaria |
| [Lettura delle righe Engram su Linux](../../engine/tests/dsv41/ds4_flow_test.cpp) | 2.048 righe in ordine sparso, scale in cache, letture incomplete e indici di file non validi |
| [Verifica dei pesi selezionati](../../engine/tests/dsv41/ds4_q10_test.cpp) | Una modifica all’ultimo byte viene rifiutata con e senza lettura anticipata |
| [Kernel di prefill](../../engine/tests/dsv41/ds4_prefill_test.cu) | Router, punteggi degli indici, attenzione, sei formati IQ e somme degli esperti su ciascuna GPU |

Per la verifica di IQ1_S abbiamo usato pesi reali, un esperto per layer e gruppi da 1 a 6.

Abbiamo anche eseguito 18 richieste sul modello completo con la posizione degli esperti bloccata.
Abbiamo ricompilato entrambi i motori con GCC 13.4.0 e CUDA 13.0.88. Tutte le 552 righe di 129.280
logits FP32 coincidono bit per bit, come i 500 token generati. Le prove includono sia la generazione
greedy sia quella speculativa.

Nella [prova di interruzione con immagini](../../terminal/tools/check_resume.py) abbiamo chiuso lo
stream dopo otto frammenti. Con la stessa immagine e una modifica in coda, il server ha riutilizzato
1.510 token su 1.526 e letto gli ultimi 16 in 858,9 ms. Cambiando l’immagine ha riletto tutti i 1.526
token in 10.998 ms. Abbiamo misurato questi tempi sulla [macchina di sviluppo](../hardware/README.it.md)
prima di cambiare i 51 esperti. Abbiamo ripetuto la prova con 398 esperti instradati di Mix-256G.
Il server ha riutilizzato 1.510 token con la stessa immagine e nessuno con quella nuova. La prova chiede
il colore con il ragionamento disattivato. Il livello predefinito del server resta Max.

Per verificare la mappa esegui `python3 terminal/tools/strata_experts.py --check`. La
[guida ai controlli](../INSTALL.md#troubleshooting) copre i kernel CPU e CUDA, il download, il server
HTTP e la ripresa di un turno.

## La configurazione scelta

| Impostazione | Valore |
| --- | --- |
| Sessioni | 1 |
| Contesto | 1.048.576 token |
| Output massimo | 393.216 token |
| Livello di ragionamento | Max |
| Thread CPU | 12 |
| Thread Engram | 12 |

Il ragionamento rientra nel limite di output. Il contesto rimasto dopo il prompt può ridurlo.
La [configurazione](../../terminal/recipe/deepseek-1214.json) assegna 20 layer a ogni scheda.
Il prefill usa quattro lettori per scheda, una soglia di 192 token nuovi e blocchi di 8.192 token al
massimo. DSpark e la parte visiva girano sulla prima scheda.

[Come leggere i tempi](../lang/LEZIONI.it.md) · [Modello e file](../lang/ORCAROUTER.it.md) · [Strata](../lang/README.it.md)
