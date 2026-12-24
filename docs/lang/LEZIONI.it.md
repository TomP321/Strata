# DeepSeek-V4.1-Flash-1214 su due RTX 4060 Ti da 16 GiB

Queste misure provengono dal server in uso sul Threadripper. Per la prova di interruzione della sezione 6
abbiamo ridotto i limiti di potenza e frequenza delle GPU.
La [versione inglese](../LESSONS.md) riporta i tempi dei cinque compiti di programmazione.
La versione pubblicata è stata compilata e controllata senza ripetere le generazioni.

## Configurazione

| Voce | Valore |
| --- | --- |
| Macchina | Linux x86_64, Threadripper 1920X con 12 core, 24 thread e 2 nodi NUMA, 128 GiB di RAM, NVMe locale da 512 GB |
| GPU | 2 × RTX 4060 Ti 16 GiB con impostazioni di fabbrica, ciascuna su PCIe Gen3 x8 |
| Modello | DeepSeek-V4.1-Flash-1214, GSQ-RCO IQ2_XXS, cinque shard GGUF |
| Engram | Safetensors MXFP8 originali, layer 1 e 14 |
| Visione | BF16, residente su CUDA 0 |
| DSpark/MTP | Disattivato |
| Capacità di contesto | 1.048.576 token allocati |
| Limite di output | 393.216 token incluso il ragionamento, entro il contesto residuo |
| Effort | max |
| Server | Porta 8080 su loopback |
| Layer | 40 layer in serie, da 0 a 19 su GPU 0, da 20 a 39 più la testa su GPU 1 |
| Esperti | 384 instradati per layer, 6 scelti per token più la parte condivisa |
| Collocazione degli esperti | 715 e 734 fissi in VRAM sulle due GPU, fino a 28 recenti per layer |

## Lezioni

### 1. Pochi esperti in VRAM hanno servito la maggior parte degli accessi

Su 15.360 esperti, 715 restavano sulla prima GPU e 734 sulla seconda. Strata ha copiato in RAM 12.934 dei 13.911
esperti rimanenti e ne ha letti 977 direttamente dai file. Ciascun layer può inoltre tenere in VRAM fino a 28
esperti usati di recente. Durante il decode del primo compito il 76,62% degli accessi ha trovato l’esperto in VRAM.
[Come funziona la cache](../DEEPSEEK41.md#which-experts-stay-in-memory).

Un solo task è un campione ridotto. Conviene registrare la percentuale di accessi serviti dalla VRAM sul proprio
carico prima di decidere quanta VRAM dedicare agli esperti.

### 2. Sfruttare l'inattività delle GPU può costare VRAM agli esperti

I layer girano in serie, quindi ogni GPU attende mentre l'altra lavora. Il decode sfrutta parte di quell'attesa
dividendo per righe intere, 75/25 tra le due GPU, le proiezioni Q_B, O_A e O_B idonee, memorizzate in Q5_K. Il
carico medio delle GPU in decode è stato di circa il 57-58% su ciascuna scheda, senza swap.

Ridurre l'inattività può costare VRAM che altrimenti ospiterebbe esperti. Queste note non contengono un'esecuzione
senza la divisione, quindi conviene confrontare i due casi sulla propria macchina prima di adottarla.

### 3. Dividere per righe intere e verificare a runtime

Con righe intere ogni valore in uscita è calcolato per intero su un solo dispositivo. Il primo controllo a runtime
ha confrontato le 120 proiezioni con il calcolo su una sola GPU. I 1.843.200 valori FP32 coincidevano bit per bit. Il
controllo riguarda solo quelle proiezioni, su questa build e questo hardware.

### 4. Il routing è calcolato in anticipo

Il lato CPU del motore usa AVX2. Il routing è calcolato in anticipo, così il motore sa quali esperti servono a un
token prima di usarli. Nel primo task il 23,38% degli accessi non ha trovato l'esperto in VRAM, e sono questi i
casi in cui l'anticipo può aiutare. Queste note non contengono una misura separata del suo effetto.

### 5. Staging del prefill e slot sul dispositivo sono impostazioni distinte

Il prefill fa passare molti token insieme attraverso un layer e tocca molti più esperti di un passo di decode. La
build in esercizio usa uno staging sull'host di 32 per dispositivo, a fronte di 16 slot sul dispositivo. Lo staging
usa RAM e gli slot usano VRAM.

### 6. I checkpoint di prefisso premiano i prompt stabili

Il server crea in automatico i checkpoint e li riusa soltanto quando l'intero prefisso coincide.
Per queste tre misure abbiamo usato prompt di solo testo.

| Caso | Token del prompt | Token riusati | Prefill senza checkpoint (s) | Prefill con checkpoint (s) |
| --- | --- | --- | --- | --- |
| Prompt a freddo | 8192 | nessuno | 31,064 | 31,206 |
| Prompt modificato | 8236 | 8176 | 29,645 | 2,370 |
| Nuova sessione OpenCode, stesso lungo prefisso di sistema | 3339 | 3297 | 20,794 | 1,623 |

Nel caso della sessione il tempo totale del client è sceso da 23,749 s a 4,616 s. I 60 e i 42 token non riusati
hanno comunque richiesto 2,370 s e 1,623 s, quindi anche una coda breve ha un suo costo. Una modifica all'inizio
del prompt ha imposto il ricalcolo completo, quindi conviene tenere in testa il testo stabile e in coda ciò che
cambia.

Le prime due righe sono misure standalone, la terza è stata presa tramite OpenCode. Ogni tempo è una misura singola
e nessuno è una garanzia di velocità.

#### Riprendere un turno interrotto

L'ultimo token del prompt sostituisce il checkpoint che conservava lo stato a inizio lettura. Se uno strumento
restituisce poco testo, può mancare un altro checkpoint vicino. In una singola sessione di testo, quando non
sono previsti altri punti di ripristino, il motore conserva quello iniziale tra i punti che ha già a disposizione.
Salva lo stesso stato senza suddividere la lettura del prompt.

Abbiamo eseguito una prova con una sessione isolata di OpenCode a effort max, codice Python sintetico e limiti
di 125 W e 1.800 MHz per GPU. Abbiamo interrotto la risposta dopo 426 token, chiesto a OpenCode di continuare
e interrotto di nuovo il turno durante il prefill. Ogni volta abbiamo inviato tre richieste di interruzione.
Solo la prima ha trovato un turno attivo.

| Turno | Token del prompt | Riutilizzati | Letti | Prefill (s) |
| --- | ---: | ---: | ---: | ---: |
| Sorgenti Python dopo un breve controllo su file | 178.247 | 1.433 | 176.814 | 483,292 |
| Risultato dello strumento, interruzione durante il decode | 179.350 | 178.327 | 1.023 | 14,086 |
| Prima ripresa, interruzione durante il prefill | 179.784 | 179.350 | 434 | 11,912 |
| Richiesta del nome della funzione | 179.824 | 179.350 | 474 | 12,426 |

Nell'ultimo turno coincidevano 179.781 token. Il punto di ripristino più recente entro quel prefisso era a
179.350 token. Il modello ha restituito il nome corretto della funzione. La prova verifica la ripresa della
sessione. I prompt cambiano tra le righe, quindi i tempi non misurano il guadagno di velocità.

#### Riprendere un turno con immagini

Due immagini possono avere lo stesso numero di token e pixel diversi. Prima di riusare un punto il server
controlla la posizione di ogni immagine e l'hash delle dimensioni e dei pixel. Se si aggiunge, si rimuove o
si cambia un'immagine, i punti successivi all'inizio di quell'immagine vengono esclusi. I punti restano in
memoria con la conversazione.

Abbiamo inviato 59 immagini sintetiche tramite l'API di chat. Il turno successivo ha aggiunto 1.014 token.
Abbiamo chiuso lo stream durante il prefill e modificato gli ultimi tre token. Alla ripresa, su 2.292 token
Strata ne ha riusati 2.274 e ne ha letti 18 in 1,411 s. Dopo un'altra interruzione durante il decode ne ha
letti 19 in 0,985 s. In entrambi i casi ha riusato tutte le immagini. In una prova separata abbiamo sostituito
un'immagine con un'altra delle stesse dimensioni. Gli ID dei token sono rimasti identici e il server ha letto
la nuova immagine.

Abbiamo provato anche con sei immagini sintetiche in OpenCode, inviando tre interruzioni durante il decode e
tre durante il prefill successivo. Sull'ultimo prompt Strata ha riusato 2.427 token su 2.469 e ha letto gli
altri 42 in 1,940 s.

### 7. Quanto tempo hanno richiesto i cinque compiti

Cinque task indipendenti di generazione di codice a turno singolo sono stati completati su dieci previsti. Ognuno è
stato eseguito una sola volta con un client OpenCode isolato, con effort max, senza strumenti e senza cache hit. In
totale il prefill ha elaborato 3659 token di input in 70,2326 s e il decode ha generato 82.506 token, ragionamento
incluso, in 4351,9008 s. Dividendo i token totali per i secondi totali si ottengono 52,10 tok/s in prefill e 18,96
tok/s in decode.

- Il 95,2% dei token generati era ragionamento, quindi il tempo al primo token generato dice poco sul tempo al
  primo codice visibile. I due tempi vanno riportati separatamente. Qui non compare nessuno dei due.
- In queste misure la velocità di prefill è cambiata molto con la lunghezza del prompt. I cinque prompt OpenCode da
  709 a 756 token hanno dato 52,10 tok/s, mentre il prompt a freddo standalone da 8192 token della lezione 6 ha
  richiesto 31,064 s, circa 264 tok/s. Conviene indicare il prefill in secondi per una lunghezza di prompt
  dichiarata.
- Il contesto da 1.048.576 token è una capacità allocata. Anche la prova di interruzione della sezione 6
  è arrivata solo a 179.824 token di input. La generazione più lunga dei cinque compiti era di 28.191 token.

### 8. Che cosa hanno verificato i test

Sui cinque task la build locale e un provider esterno hanno superato ciascuno 49 dei 50 gruppi di controlli fissi.
Cinque task sono troppo pochi per confrontarli. Altri casi limite hanno comunque fatto emergere problemi nel codice
generato, per esempio un overflow di interi in SQLite e un lettore CSV che tratteneva la riga precedente. Non
facciamo alcuna affermazione generale sull'accuratezza.

Correzioni e misure da altre macchine sono molto gradite.
