# Come abbiamo ottimizzato DeepSeek-V4.1-Flash-1214 su due RTX 4060 Ti

[English](../../OPTMIZATION.md) · [Configurazione](../../terminal/recipe/deepseek-1214.json) · [Risultati con OpenCode](LEZIONI.it.md) · [OrcaRouter](ORCAROUTER.it.md)

[Hardware](#la-macchina-di-prova) · [Decode](#quanto-costa-un-token) · [Esperti](#dove-tenere-gli-esperti) · [CPU](#come-far-partire-prima-la-cpu) · [GPU](#come-dividere-le-proiezioni-di-attenzione) · [NVMe](#come-ridurre-le-attese-per-engram) · [Risultati](#i-risultati-delle-prove-brevi-di-decode) · [Prefill](#come-leggere-un-prompt-nuovo) · [Ripresa](#come-riprendere-una-sessione) · [Verifiche](#come-verificare-una-modifica)

Sulla macchina di prova con **GSQ-RCO**, dopo una modifica a un prompt di 8.236 token abbiamo risparmiato **27,275 secondi** rileggendo solo
gli ultimi 60 token. Su cinque compiti lunghi in OpenCode Strata ha generato **82.506 token in
4.351,90 secondi**, in media **18,96 token/s**. Le due misure descrivono momenti diversi di una
sessione di programmazione. Se dopo un'interruzione l'editor sembra ripartire da zero, conviene
[controllare il prefisso](#come-riprendere-una-sessione). Se passa troppo tempo fra un token
e il successivo, conviene esaminare [il lavoro per token](#quanto-costa-un-token).

## La macchina di prova

Abbiamo usato un Threadripper 1920X con 12 core fisici su due nodi NUMA, 128 GiB di RAM, un NVMe
da 512 GB e due RTX 4060 Ti da 16 GiB, ciascuna su PCIe Gen3 ×8. Abbiamo ottimizzato il motore
per una conversazione attiva. Il modulo di visione BF16 rimane sulla GPU 0. Il ragionamento parte
da **Max** e MTP è spento. Il server alloca 1.048.576 token di contesto. Ragionamento e risposta
possono occupare fino a 393.216 token nello spazio rimasto. Nelle prove non abbiamo riempito
l'intera finestra.

| | [GSQ-RCO IQ2_XXS](../DEEPSEEK41.md) | [OrcaRouter Abliterated Mix-128G](ORCAROUTER.it.md) |
| --- | --- | --- |
| Dove gira | Terminale di questo repository | Build locale separata |
| Pesi del router | BF16 | F32 |
| Engram ai layer 1 e 14 | File originali MXFP8 | IQ4_NL nella parte 2 del GGUF |
| Righe di attenzione ripartite nel decode | Q5_K | Q4_K e Q5_K |
| Punteggi iniziali degli esperti | Profilo fisso incluso nella ricetta | Si parte senza graduatoria e si raccoglie un profilo separato |

I tempi riportati si riferiscono alla build **GSQ-RCO** in uso sulla macchina, salvo dove indichiamo
Mix-128G. Abbiamo verificato a parte i sorgenti pubblicati. Cambiando i pesi cambiano gli accessi agli
esperti, la memoria occupata e il testo generato. Ogni variante richiede prove di velocità e di qualità proprie.

## Quanto costa un token

Ogni token attraversa 40 layer in ordine. La GPU 0 esegue i layer 0–19. La GPU 1 esegue i layer 20–39
e la proiezione finale. Ogni layer deve ricevere il risultato del precedente. La somma delle percentuali
di utilizzo delle due GPU dice poco sul tempo necessario per completare tutti i passaggi.

Con Nsight Systems abbiamo seguito un prompt Python di 91 token dopo aver spostato l'attesa della CPU
e prima di ripartire le proiezioni di attenzione. Abbiamo contato 128 passi completi di decode, escludendo
il primo token prodotto dal prefill.

| Operazione nella traccia | Media in ms per token | Cosa abbiamo studiato |
| --- | ---: | --- |
| GPU in attesa degli esperti calcolati dalla CPU | 16,273 | Quali esperti mancano in VRAM e quanto presto può partire la CPU |
| Tre proiezioni di attenzione | 12,517 | Se l'altra GPU riesce a restituire in tempo le righe assegnate |
| Gate, up e down degli esperti instradati sulla GPU | 6,599 | Quanto lavoro sulla GPU si sovrappone a quello della CPU |
| Esperti condivisi | 3,781 | Lavoro necessario per ogni token |
| Passaggio dal layer 19 al 20 | 0,103 | Costo del trasferimento fra le schede |

La tabella riporta solo alcune voci della traccia. Sui 127 intervalli fra due embedding consecutivi
la media era di 54,220 ms. L'attesa sulla GPU comprende già parte del lavoro della CPU. Sommando
anche quel tempo lo conteremmo due volte. Il kernel di attesa può far apparire occupata la GPU.
Abbiamo misurato la velocità di generazione a profiler spento. A 20 token/s ogni passo completo
deve durare in media **50 ms**.

## Dove tenere gli esperti

Ogni layer sceglie sei dei 384 esperti instradati ed esegue anche un esperto condiviso. Ogni token
comporta quindi 240 accessi fra 15.360 possibili coppie di layer ed esperto. I punteggi determinano
dove conservare i pesi. A ogni layer il router sceglie i sei esperti in base all'ingresso del modello.

Abbiamo dato metà del peso al profilo di programmazione precedente e diviso l'altra metà in parti
uguali fra tre prove di calibrazione. Abbiamo usato 516 passi di decode in Python, 514 in JavaScript e
519 in SQL. Abbiamo normalizzato i conteggi di ciascuna prova per evitare che una risposta più lunga
pesasse di più. I quattro prompt cronometrati più avanti sono rimasti fuori dalla calibrazione.
Il [Terminale](../../terminal/strata.py) controlla l'impronta dei 40 × 384 punteggi, memorizzati in
61.440 byte, e usa il profilo in sola lettura. Mix-128G parte da un profilo vuoto separato perché il
router può scegliere esperti diversi per lo stesso testo.

Sulla macchina di prova i [punteggi fissi](../../terminal/recipe/expert-scores.json) hanno assegnato
715 esperti alla GPU 0 e 734 alla GPU 1. Dei rimanenti, il motore ne ha copiati 12.934 in RAM sui due
nodi NUMA e ne ha letti 977 direttamente dai file. Linux può servire queste letture dalla cache delle
pagine. Contare ogni accesso al file come lettura fisica sovrastimerebbe il traffico dell'SSD.

La [cache del motore](../../engine/src/dsv41/ds4_model.cu) tiene anche copie degli esperti usati di
recente sulla CPU.

- `DS4_RECENT=28` fissa il massimo per layer. Lo spazio disponibile nel singolo layer può ridurlo.
- Per occupare un posto vuoto basta un utilizzo. A cache piena servono due utilizzi sulla CPU negli
  ultimi otto passi (`DS4_RECENT_NEED`, `DS4_RECENT_WIN`). I candidati più frequenti hanno la precedenza.
- `DS4_RECENT_FILLS=2` consente di avviare al massimo due copie per layer a ogni passo. Fra i posti
  disponibili il motore sostituisce quello inutilizzato da più tempo. La copia in RAM rimane disponibile.

I posti fissi contenevano il 9,4% di tutti gli esperti instradati. Insieme alle copie recenti hanno
servito dalla VRAM il **76,62%** degli accessi durante il decode del primo compito Python lungo.
Misura la percentuale sul lavoro che fai più spesso. Riservare altro spazio agli esperti recenti
può togliere il posto fisso a un esperto utile a ogni turno.

## Come far partire prima la CPU

1. **Comunicare subito le scelte.** Con `DS4_LOCAL_ROUTE_FIRST=1`, nel decode di un token il motore
   manda alla CPU le scelte del router prima di calcolare i coefficienti indipendenti di miscelazione
   del blocco feed-forward. La CPU può iniziare a leggere le righe mentre la GPU esegue l'esperto
   condiviso e quelli residenti.
2. **Dividere le righe.** Dodici thread si dividono il lavoro sulla CPU in blocchi da 32 righe
   (`DS4_LOCAL_CPU_ROWS=32`). Il [kernel AVX2](../../engine/src/quant/x86/fast.inc) ricava i segni dai dati IQ1_M con permutazioni di
   byte. La [funzione di selezione](../../engine/src/dsv41/ds4_gg_cpu.cpp) usa questo percorso per un
   token, almeno 32 righe e larghezza 5.120 o 2.304. Le altre dimensioni conservano il percorso
   precedente. In 36 confronti appaiati su esperti sintetici con formati misti il guadagno mediano
   di velocità sul solo calcolo CPU è stato del 3,03%. La nuova variante ha vinto 26 confronti.
3. **Aspettare alla somma.** Con `DS4_LOCAL_WAIT_COMBINE=1` la GPU può quantizzare le attivazioni ed
   eseguire la proiezione down mentre lavora la CPU. [`moe_down`](../../engine/src/dsv41/ds4_gguf.cu)
   verifica il numero di sequenza atteso e mantiene la barriera di memoria subito prima di combinare
   i risultati. L'ordine della somma rimane invariato. Il prefill a blocchi segue una sequenza propria.

Altre due modifiche riducono il lavoro [su CUDA](../../engine/src/dsv41/ds4_model.cu). Il router di
GSQ-RCO mantiene i pesi BF16 e li espande in FP32 nei registri. Lo spazio per 20 router è sceso da
150 a 75 MiB per scheda. I 1.893.888 valori del confronto sintetico coincidono bit per bit. Mix-128G
mantiene il router F32. Quando l'attenzione tiene **tutte** le chiavi, `DS4_LOCAL_FULL_INDEX=1` scrive
direttamente gli indici in ordine. Il motore aggiorna comunque la cache KV e calcola i punteggi
quando deve scegliere un sottoinsieme.

## Come dividere le proiezioni di attenzione

La scheda che esegue il layer conserva le matrici intere per il prefill. Nel decode di un token
`DS4_LOCAL_DUO=7` le permette di affidare all'altra scheda l'ultimo quarto delle righe di tre
proiezioni. Queste sono le dimensioni in [`duo_init` e `duo_mv`](../../engine/src/dsv41/ds4_model.cu).

| Proiezione | Righe in uscita | Sull'altra GPU | GSQ-RCO | Mix-128G |
| --- | ---: | ---: | --- | --- |
| `attn_q_b` | 32.768 | 8.192 | Q5_K | Q4_K |
| `attn_output_a` | 8.192 | 2 gruppi interi da 1.024 | Q5_K | Q5_K |
| `attn_output_b` | 5.120 | 1.280 | Q5_K | Q4_K |

La seconda GPU legge l'ingresso FP32 dalla memoria host mappata. Gli eventi CUDA ordinano i
trasferimenti e la GPU che esegue il layer copia le righe ricevute nelle posizioni finali. Ogni
prodotto scalare si completa su una sola scheda. Si evita così di sommare risultati parziali fra GPU.

- **Tempo.** In una prova isolata con Q5_K, le tre proiezioni hanno richiesto 314,72 e 316,01 µs per
  layer, a seconda della scheda di partenza. Con la suddivisione sono bastati 244,74 e 246,13 µs. A
  parità di tutto il resto, il risparmio su 40 layer sarebbe di circa 2,8 ms.
- **Spazio.** Le copie dei pesi Q5_K hanno occupato 385 MiB per scheda. Anche riducendo la riserva
  richiesta da 448 a 384 MiB, i posti fissi per gli esperti sono scesi da 1.550 a 1.449. Il lavoro
  aggiuntivo sulla CPU può assorbire il tempo risparmiato sull'attenzione.
- **Verifica.** Con `DS4_LOCAL_DUO_CHECK=1`, al primo utilizzo di ogni proiezione la GPU che esegue il
  layer calcola anche l'intera matrice. Su GSQ-RCO tutti gli 1.843.200 valori FP32 di 120 proiezioni
  coincidono bit per bit. Su Mix-128G abbiamo provato a parte le matrici scaricate, con ingressi
  sintetici in entrambe le direzioni. Tutti i 3.686.400 valori coincidono. La verifica riguarda
  solo queste proiezioni.

## Come ridurre le attese per Engram

Il motore legge le righe dei layer 1 e 14 con 12 thread. Se il prompt entra in un unico blocco
compatibile, `DS4_LOCAL_SINGLE_EG=1` consente di preparare il secondo gruppo di righe mentre i primi
layer sono in esecuzione. Una lettura breve può comunque bloccare un intero layer. Oltre ai MB/s
abbiamo misurato la latenza dopo un periodo di inattività.

Sul Patriot P320 abbiamo osservato pause lunghe appena superata la soglia di inattività di 100 ms
del controller. Abbiamo ripetuto le stesse letture casuali con una pausa di 105 ms fra i lotti,
cambiando solo la tolleranza alla latenza del controller e poi ripristinandola. Ogni riga riassume
24 lotti.

| Tolleranza alla latenza | Tempo mediano per lotto | Lotti oltre 20 ms |
| --- | ---: | ---: |
| 100.000 µs | 83,01 ms | 21 |
| 0 µs | 1,82 ms | 0 |
| 100.000 µs ripristinati | 82,91 ms | 22 |

Abbiamo misurato il risveglio di una specifica unità. La maggior parte dei token non incontra quella
pausa. Il servizio locale richiede bassa latenza su quel controller finché è attivo e ripristina
l'impostazione precedente all'arresto. Questo può aumentare il consumo a riposo. L'installazione
pubblica lascia invariate le impostazioni energetiche del disco.

## I risultati delle prove brevi di decode

Abbiamo inviato al server gli stessi quattro prompt a temperatura 0 con seme 4175. Due esercizi erano
in Python, uno in JavaScript e uno in SQL. Abbiamo escluso la calibrazione e il riscaldamento. Nessun
prompt ha riutilizzato un prefisso. Il client di prova chiudeva lo stream intorno ai 512 token generati
se la risposta era ancora in corso. Ogni riga parte dalle impostazioni della precedente. Per ciascun
insieme di prove dividiamo i token generati per il tempo totale di decode.

| Modifica | Generati | Decode (s) | Tutti e quattro (token/s) | Due prove Python (token/s) |
| --- | ---: | ---: | ---: | ---: |
| Profilo per il codice, fino a 28 esperti recenti | 1.803 | 103,6831 | 17,39 | 17,64 |
| Righe AVX2 | 1.898 | 105,4463 | 18,00 | 17,96 |
| Attesa alla somma | 1.850 | 97,7449 | 18,93 | 18,81 |
| Latenza dell'NVMe (solo servizio locale) | 1.849 | 96,1822 | 19,22 | 19,32 |
| Router BF16, routing anticipato e indici diretti | 1.840 | 93,5571 | 19,67 | 19,80 |
| Suddivisione delle tre proiezioni e modifica della riserva | 1.871 | 97,1637 | 19,26 | 19,997 |

Nell'ultima coppia di prove Python il motore ha generato 1.046 token in 52,308 s, poco sotto i 20 token/s.
Abbiamo mantenuto la suddivisione per l'uso con Python e OpenCode. La velocità media sui quattro
esercizi è scesa. Nei due turni brevi di OpenCode la prima configurazione ha generato 346 token
a 18,14 token/s e la seconda 743 token a 18,61 token/s.
Sono cambiati sia il numero di token sia gli esperti selezionati. Abbiamo eseguito ogni prova una volta,
cambiato la latenza NVMe a server caldo e in alcuni passaggi modificato più impostazioni insieme.
La tabella aiuta a scegliere quale confronto ripetere. Per il decode prolungato sono più indicativi i
[cinque compiti lunghi](LEZIONI.it.md#7-quanto-tempo-hanno-richiesto-i-cinque-compiti).

## Come leggere un prompt nuovo

Il prefill può richiedere molti esperti di uno stesso layer. Il motore prepara i pesi in RAM e li
trasferisce a lotti in un buffer circolare in VRAM. `DS4_LOCAL_STAGE_X2=1` raddoppia i posti in RAM
per ciascuna GPU lasciando invariati il buffer in VRAM e la suddivisione in lotti. Con GSQ-RCO abbiamo
osservato 32 posti in RAM e 16 in VRAM per scheda. L'aumento complessivo è stato di circa 313 MiB di RAM.

Il prefill di otto prompt da 127 a 8.236 token ha richiesto 116,722 s con i buffer più piccoli e
115,474 s con quelli più grandi. La differenza in una sola serie è modesta. Il solo prompt di
8.192 token è passato da 30,528 a 31,064 s. `--prefill-chunk 8192` regola il lavoro per blocco.
Un prompt lungo attraversa più blocchi e la generazione ha un limite separato.

## Come riprendere una sessione

Il prefisso comune è la sequenza di token che coincide dall'inizio del prompt. Per riutilizzarlo
serve anche uno stato del motore salvato entro la prima differenza. [Il server](../../engine/src/dsv41/ds4_main.cpp)
sceglie i punti di ripristino che può conservare durante la lettura senza dividere il blocco in parti
più piccole.

- **Istruzioni stabili.** `DS4_LOCAL_CONTEXT_MARK=128803` identifica il primo messaggio dell'utente
  in questo tokenizer. Con le impostazioni predefinite, in un prompt testuale il motore può conservare
  le istruzioni di sistema e gli strumenti se il primo messaggio inizia fra 1.024 e 16.384 token e
  ne seguono almeno altri 32.
- **Piccole modifiche.** Se la lettura lo permette e ci sono almeno 1.024 nuovi token di testo, il motore
  prova anche a salvare un punto a 16 token dalla fine. Quando uno strumento restituisce poche righe,
  l'ultimo token può sovrascrivere il punto di inizio della lettura. In una singola sessione, se non
  sono previsti altri punti, il motore conserva l'inizio in un posto separato. Questo aiuta quando
  l'editor interrompe di nuovo il turno durante il tentativo di ripresa.
- **Immagini.** Il [controllo del prefisso](../../engine/src/dsv41/ds4_marks.hpp) confronta in entrambe
  le direzioni la posizione di ciascuna immagine e l'impronta delle dimensioni e dei pixel. Se cambia
  un'immagine, ne viene inserita o rimossa una, oppure il prefisso finisce dentro l'immagine, il riuso
  si ferma al suo inizio. La conversazione conserva il punto di partenza. Con almeno 512 nuovi token il
  motore può anche salvare un punto vicino alla fine, dopo l'ultima immagine. Un riavvio azzera i punti
  in memoria.

| Prompt | Senza punti automatici | Con punti automatici | Riutilizzati | Letti |
| --- | ---: | ---: | ---: | ---: |
| 8.192 token nuovi | 31,064 s | 31,206 s | 0 | 8.192 |
| 8.236 token dopo una modifica in coda | 29,645 s | 2,370 s | 8.176 | 60 |
| 3.339 token in un'altra sessione OpenCode con le stesse istruzioni | 20,794 s | 1,623 s | 3.297 | 42 |

Ogni valore di tempo viene da una singola misura di prefill. Per l'ultima riga il server è rimasto
attivo fra le sessioni. Mettere all'inizio di un prompt lungo un orario che cambia o l'ultimo risultato
di uno strumento può far perdere il vantaggio.

In una [prova di interruzione separata](LEZIONI.it.md#riprendere-un-turno-interrotto) a 125 W e
1.800 MHz per scheda, coincidevano 179.781 token su 179.824. L'ultimo punto valido era a 179.350.
Restavano quindi **474 token da leggere** anche se solo 43 erano diversi. Con sei immagini in OpenCode
l'ultimo tentativo ha letto 42 token su 2.469 in 1,940 s. In una prova a parte, sostituendo un'immagine
con un'altra delle stesse dimensioni, il server ha letto quella nuova.

## Come verificare una modifica

Dalla radice del progetto esegui il [test dei punti di ripristino](../../engine/tests/dsv41/ds4_marks_test.cpp).
Funziona senza pesi e senza GPU. Se passa, restituisce il codice 0.

```sh
mkdir -p build
c++ -std=c++20 -Iengine/src/dsv41 engine/tests/dsv41/ds4_marks_test.cpp -o build/ds4-marks-test
./build/ds4-marks-test
```

Con il [server avviato](../INSTALL.md#connect-a-coding-tool), controlla prima il modello. Invia una
richiesta alla volta e leggi i dati dell'ultima richiesta conclusa. I comandi mostrano conteggi e
tempi senza il testo dei prompt.

```sh
base=http://127.0.0.1:8080
curl -fsS "$base/v1/models" | jq '.data[] | {id, limit}'
curl -fsS "$base/metrics" | jq '.requests[0] | select(. != null) |
  {finish, prompt_tokens, reused, prompt_ms, engine_generated, decode_ms, decode_tok_s}'
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw,temperature.gpu --format=csv
```

1. **Controlla il primo decode.** Se usi questo repository cerca `duo verified 120 projections` e
   i valori di `stages` e `ring` per ciascuna GPU in `terminal/.state/server.log`. Escludi la prima
   verifica dalle misure a regime.
2. **Confronta le stesse condizioni.** Mantieni invariati pesi, punteggi degli esperti, limiti di
   frequenza, elenco degli strumenti, campionamento e ordine dei prompt. Alterna le due configurazioni
   in più prove. Misura separatamente un prompt nuovo, una modifica in coda e una ripresa dopo
   l'interruzione. Verifica che cambiando un token iniziale o un'immagine il motore riparta da un
   punto ancora valido. Per isolare la suddivisione delle righe, in una copia di prova confronta
   `DS4_LOCAL_DUO` a `"0"` e a `"7"` nella [ricetta](../../terminal/recipe/deepseek-1214.json).
   Riavvia il server fra le prove e annota quanti esperti fissi trovano posto. Entrambe le prove usano due GPU.
3. **Conta il lavoro.** Per le richieste complete dividi i nuovi token del prompt per i secondi di
   prefill. Per il decode dividi il totale dei token generati dal motore per i secondi totali di decode.
   Misura a parte nel client l'attesa fino alla prima risposta visibile. Sui cinque compiti lunghi il
   ragionamento ha assorbito il 95,2% dei token generati.
4. **Verifica la risposta.** Esegui gli stessi test sui due programmi generati. La parità bit per bit
   di una proiezione CUDA non dice se il programma gestirà un input vuoto o un ultimo record incompleto.

[Passare a un singolo Xeon E5-2680 v4](../XEON_E5_2680_V4.md) · [Installazione](../INSTALL.md)
