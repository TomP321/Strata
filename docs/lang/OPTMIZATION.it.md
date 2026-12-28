# Come abbiamo ottimizzato DeepSeek-V4.1-Flash-1214 Abliterated Mix-128G su due RTX 4060 Ti

[English](../../OPTMIZATION.md) · [Installazione](../INSTALL.md) · [Configurazione](../../terminal/recipe/deepseek-1214.json) · [Risultati con OpenCode](LEZIONI.it.md) · [OrcaRouter](ORCAROUTER.it.md)

[Hardware](#la-macchina-di-prova) · [Preparazione](#prima-del-primo-avvio) · [Esperti](#come-preparare-gli-esperti) · [Routing](#come-far-partire-prima-la-cpu) · [DSpark](#come-verificare-i-token-proposti) · [Prefill](#come-leggere-un-prompt-nuovo) · [Attenzione](#come-scrivere-direttamente-gli-indici-di-attenzione) · [Proiezione finale](#come-riorganizzare-la-proiezione-finale) · [Ripresa](#come-riprendere-una-sessione-di-programmazione) · [Verifiche](#come-verificare-una-modifica) · [Configurazione](#la-configurazione-scelta) · [Decode](#quanto-costa-un-token)

Questa è una build indipendente di Strata per DeepSeek-V4.1-Flash-1214 Abliterated Mix-128G. L'abbiamo ottimizzata
per una sola sessione su due schede da 16 GiB. Nelle prove brevi il decode è passato da **16,96 token/s** con il
motore originale e MTP disattivato a **26,01 token/s** con questa ricetta. I
[compiti Python completi](LEZIONI.it.md) durano molto di più e danno una velocità diversa.

Ora il routing parte prima, quindi il lavoro della CPU e quello di CUDA possono sovrapporsi. Il kernel per CPU
elabora le righe degli esperti in batch. L'attenzione scrive direttamente i propri indici quando mantiene tutte le
posizioni. La proiezione finale ha un nuovo layout sulla GPU.

Se dopo un'interruzione l'editor sembra ripartire da zero, conviene
[controllare prima il prefisso](#come-riprendere-una-sessione-di-programmazione). Se ogni nuovo token arriva
lentamente, conviene seguire [un token attraverso il motore](#quanto-costa-un-token).

## La macchina di prova

Abbiamo usato Linux su un Threadripper 1920X con due nodi NUMA, 128 GiB di DDR4 e un'unità NVMe. Entrambe le schede
eseguono CUDA alle frequenze di fabbrica su PCIe Gen 3 ×8.

| Collocazione | GPU 0 | GPU 1 |
| --- | --- | --- |
| Layer principali | 0–19 | 20–39 |
| Altre parti | Visione BF16, blocchi DSpark 40–42 | Proiezione finale |
| Esperti residenti all'avvio | 894 | 1.084 |

Il [rapporto di avvio](../../engine/src/dsv41/ds4_model.cu) conta 1.978 esperti residenti. Di questi, 1.954
appartengono ai layer principali e 24 a DSpark. Nei 27 posti riservati a DSpark sono compresi tre posti di
scorta, uno per blocco. Il conteggio esclude i posti di scorta e le copie recenti. Gli altri 13.766 esperti
risiedono nella RAM di sistema. La [tabella dei layer](../../terminal/recipe/layers.csv) riporta i formati.

## Prima del primo avvio

1. Seguire la [guida all'installazione](../INSTALL.md).
2. Riservare 234.049.771.552 byte per gli shard del modello, il file di visione corrispondente e il predittore DSpark.
3. Tenere il secondo shard sull'NVMe. Contiene i pesi Engram in IQ4_NL. Dodici worker Engram li leggono solo quando
   servono ai layer 1 e 14.
4. Partire dalla [configurazione di esecuzione](../../terminal/recipe/deepseek-1214.json) fornita.

## Come preparare gli esperti

A ogni layer principale il router sceglie sei dei 384 esperti per ciascun token. Viene eseguito anche un esperto
condiviso. L'esperto condiviso usa Q5_K e il router resta in F32.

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

Queste verifiche riguardano i singoli kernel. Abbiamo controllato le risposte separatamente su
[dieci compiti Python con OpenCode](LEZIONI.it.md).

## La configurazione scelta

| Impostazione | Valore |
| --- | --- |
| Sessioni | 1 |
| Contesto | 1.048.576 token |
| Output massimo | 393.216 token |
| Livello di ragionamento | Max |
| Worker CPU | 12 |
| Worker Engram | 12 |

Il ragionamento rientra nel limite di output. Il contesto rimasto può ridurre ulteriormente quel limite. La
[configurazione di esecuzione](../../terminal/recipe/deepseek-1214.json) contiene le impostazioni che abbiamo usato.

Nella [ricetta distribuita](../../terminal/recipe/deepseek-1214.json) il prompt segue il percorso a blocchi a
partire da 192 token nuovi. I lettori sono otto per scheda. Con sei lettori e la soglia di passaggio a 320 token, la
lettura di 4.096 token ha richiesto 18,078 secondi. Tornando a otto lettori e a 192 token, il tempo è sceso a 17,328
secondi. Fra le due prove sono cambiate entrambe le impostazioni. Con 224 token la lettura è scesa da 6,813 a 5,701
secondi. Con 288 è scesa da 9,005 a 6,192 secondi. A 512 i due tempi erano vicini, 7,307 e 7,326 secondi.

Abbiamo ripetuto le stesse richieste brevi con la proiezione Q6_K riorganizzata, il codice AVX2 per Zen e DSpark. I
[conteggi e i tempi](../../benchmarks/speed.csv) danno le velocità riportate sotto. Abbiamo usato il livello di
ragionamento Max, top_p 1,0 e seed 4175. Il client ha fermato ogni stream di decode a una lunghezza prestabilita.
Abbiamo diviso il totale dei token generati per il tempo complessivo di decode. Le prime due prove hanno usato il
motore v0.2.40 non modificato con gli stessi pesi Mix-128G.

| Motore | MTP | T=0, 6 compiti (tok/s) | T=1, 4 compiti (tok/s) | Token generati | Decode (s) | Token/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| v0.2.40 | Disattivato | 16,65 | 17,49 | 3.359 | 198,004 | 16,96 |
| v0.2.40 | Attivato | 13,30 | 13,38 | 3.388 | 254,181 | 13,33 |
| Questa build | Attivato | 26,16 | 25,79 | 3.392 | 130,388 | 26,01 |

In una breve prova con OpenCode, Strata ha letto 3.388 token in 16,718 secondi e poi ne ha generati 700 a 23,20
token/s. La richiesta successiva ha riutilizzato 4.088 token, ne ha letti 50 in 1,345 secondi e ne ha generati 73 a
23,4 token/s. I due turni sono durati 48,10 e 5,47 secondi dall'inizio alla fine. Abbiamo verificato la funzione
Python su 1.556 input. Per il tempo dedicato ai programmi completi e i risultati di ogni risposta, vedere i
[dieci compiti più lunghi con OpenCode](LEZIONI.it.md).

Per verificare la proiezione riorganizzata senza i pesi, seguire le
[istruzioni per il test CUDA](../INSTALL.md#troubleshooting). Il test confronta ogni bit dell'output con il matvec
originale, da una a otto colonne, su righe sintetiche. Controlla anche che invertendo il layout si recuperino i byte
di ingresso.

Per la richiesta di 4.110 token che seguiva il prompt lungo, il motore originale ha riletto tutti i 4.110 token. Con
i checkpoint del prefisso Strata ne ha riutilizzati 4.080 e ne ha letti 30 in 0,999 secondi. Qui una piccola
modifica può far risparmiare più tempo di una variazione della velocità di decode.

## Quanto costa un token

Questa è l'ultima prova con quattro prompt a temperatura 1,0. Abbiamo contato 1.293 token emessi in 50,139 secondi.
Una proposta può essere rifiutata dopo che la CPU ha già lavorato su quella posizione. Abbiamo attribuito quel
lavoro ai token effettivamente emessi.

| Misura | Per token emesso |
| --- | ---: |
| Decode, tempo trascorso | 38,78 ms |
| Proposte di DSpark | 5,31 ms |
| Verifica | 30,87 ms |
| Lavoro della CPU sugli esperti | 20,57 ms |
| Di cui gate e up IQ | 11,84 ms |
| Di cui down IQ | 6,17 ms |

Durante la proposta e la verifica il lavoro della CPU si sovrappone a quello della GPU. Sommando il tempo della CPU
a quelle due righe conteremmo due volte una parte del lavoro. Per questo abbiamo lavorato sui prodotti scalari
dell'host oltre che su CUDA. In questo campione le schede hanno servito il 79,2% degli accessi agli esperti
instradati. Dei 1.022 token di proposta ne sono stati accettati 692. Sono contatori diversi. Un token può trovare
gli esperti nella cache della GPU a ogni layer ed essere comunque rifiutato.
