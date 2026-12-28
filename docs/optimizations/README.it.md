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

I prompt con almeno 192 token nuovi usano il prefill a blocchi. Strata legge fino a 8.192 token con otto lettori per
GPU.

Strata usa il bus PCI per individuare le CPU locali a ciascuna scheda. Quando è possibile i lettori vengono eseguiti
su quelle CPU. Altrimenti seguono l'affinità del processo.

Strata sceglie il percorso in base alla parte che deve leggere. Una breve modifica verso la fine di una
conversazione lunga può seguire il percorso per finestre di 16 token anche se l'intera cronologia è molto lunga.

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

## Come verificare una modifica

Ogni percorso riscritto ha una verifica dedicata.

| Modifica | Che cosa abbiamo verificato |
| --- | --- |
| Indici di attenzione diretti | 9.281.561 indici su ciascuna GPU |
| Batch IQ1_S | 6.236.160 valori FP32 bit per bit |
| Proiezione finale | 9.308.160 output bit per bit su ciascuna GPU |
| Inversione del layout della proiezione | Recuperati tutti i 542.976.000 byte |

Per la verifica di IQ1_S abbiamo usato pesi reali, un esperto per layer e gruppi da 1 a 6.

Queste verifiche riguardano i singoli kernel.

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
Il prefill usa otto lettori per scheda, una soglia di 192 token nuovi e blocchi di 8.192 token al
massimo. DSpark e la parte visiva girano sulla prima scheda.

[Come leggere i tempi](../lang/LEZIONI.it.md) · [Modello e file](../lang/ORCAROUTER.it.md) · [Strata](../lang/README.it.md)
