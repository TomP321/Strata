# DeepSeek-V4.1-Flash-1214 su due RTX 4060 Ti da 16 GiB

[English](../LESSONS.md) · [I dieci compiti](PROVE.it.md) · [Esegui le prove](../../benchmarks/README.md) · [Misure](../../benchmarks/results.csv) · [Singoli controlli](../../benchmarks/checks.csv)

Quanto tempo serve per ottenere codice Python funzionante con OpenCode? Abbiamo dato dieci compiti
in italiano a **OrcaRouter Mix-128G** con Strata e a **DeepSeek via API**. Strata ha generato
564.166 token a **20,75 token/s** durante il decode. I dieci turni hanno
richiesto 7 h 35 min 14 s.

| OpenCode | Controlli | Compiti con 10/10 | Tempo totale | Tempo mediano | Token generati | Ragionamento |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Strata · Mix-128G | 76/100 | 7/10 | 7 h 35 min 14 s | 49 min 22 s | 564.166 | 551.958 |
| DeepSeek API | 100/100 | 10/10 | 20 min 35 s | 1 min 59 s | 288.646 | 278.094 |

## Quali prove sono passate

OpenCode 2.1.4 è partito da un progetto vuoto per ogni risposta. Abbiamo chiesto un modulo Python e
lanciato dieci gruppi di controlli in processi separati. Ogni gruppo superato per intero vale un punto.
Misuriamo il tempo dall'avvio del client alla sua chiusura, ragionamento compreso. Cronometriamo a
parte i test sul codice. I collegamenti aprono le consegne complete. I numeri seguono i file. In locale
abbiamo eseguito per primi i due compiti di sicurezza.

| Compito | Strata /10 | DeepSeek /10 | Strata min:s | DeepSeek min:s | Strata token/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| [01 · Django](../../benchmarks/cases/01/prompt.txt) · Saldi dei clienti | 5 | 10 | 48:27 | 1:43 | 20,82 |
| [02 · Django](../../benchmarks/cases/02/prompt.txt) · Prenotazioni di magazzino | 10 | 10 | 62:46 | 1:00 | 20,84 |
| [03 · FastAPI](../../benchmarks/cases/03/prompt.txt) · Paginazione con cursore | 10 | 10 | 40:01 | 1:23 | 21,25 |
| [04 · FastAPI](../../benchmarks/cases/04/prompt.txt) · Richieste concorrenti | 10 | 10 | 37:49 | 2:23 | 21,05 |
| [05 · TensorFlow](../../benchmarks/cases/05/prompt.txt) · Attenzione per segmento | 0 | 10 | 50:18 | 2:15 | 20,60 |
| [06 · TensorFlow](../../benchmarks/cases/06/prompt.txt) · Layer Keras con maschere | 10 | 10 | 57:02 | 2:42 | 20,69 |
| [07 · PyTorch](../../benchmarks/cases/07/prompt.txt) · Attenzione a gruppi di query | 1 | 10 | 57:16 | 2:48 | 20,71 |
| [08 · PyTorch](../../benchmarks/cases/08/prompt.txt) · Entropia incrociata a blocchi | 10 | 10 | 50:55 | 4:24 | 20,50 |
| [09 · Sicurezza](../../benchmarks/cases/09/prompt.txt) · Permessi per campo | 10 | 10 | 29:51 | 1:00 | 20,36 |
| [10 · Sicurezza](../../benchmarks/cases/10/prompt.txt) · Rilevamento degli incidenti | 10 | 10 | 20:48 | 0:58 | 20,50 |

Entrambe le soluzioni hanno superato 76 gruppi di controlli. La piattaforma ha superato anche
gli altri 24. Tutte e 20 le risposte sono terminate regolarmente. Un solo errore può far fallire
più controlli. Per individuarne le cause abbiamo lavorato su copie delle risposte. La tabella conserva
i punteggi originali.

- [01](../../benchmarks/cases/01/test.py) · Strata · `test_half_open_window`, `test_cartesian_product`, `test_per_invoice_floor`, `test_order_and_latest_tie`, `test_batch_one_query`
- [05](../../benchmarks/cases/05/test.py) · Strata · `test_unsorted`, `test_padding_and_empty_heads`, `test_nonfinite_masked`, `test_extreme_scores`, `test_zero_rows`, `test_zero_groups`, `test_one_graph`, `test_gradients`, `test_tied_maxima`, `test_many_segments`
- [07](../../benchmarks/cases/07/test.py) · Strata · `test_grouped_heads`, `test_repeated_segment_ids`, `test_noncontiguous`, `test_masked_nonfinite`, `test_no_valid_query`, `test_empty_sequence`, `test_logits_and_ties`, `test_mqa_and_short_tail`, `test_bounded_blocks`

Nel [report dei saldi](../../benchmarks/cases/01/test.py) la risposta locale ha calcolato gli aggregati
prima di raggruppare per cliente o fattura e poi ha preso la prima riga. Con pagamenti di 30, 30 e 70 e
rimborsi di 5 e 5 ha restituito un incasso netto di 25 e un residuo di 975. I valori attesi erano 120 e
880. La risposta della piattaforma ha raggruppato le righe prima di aggregarle e ha calcolato entrambi i
valori corretti. Anche la risposta locale ha usato una sola query. Il solo conteggio delle query avrebbe
lasciato passare l'errore contabile.

Nella prova sui 75 clienti abbiamo confrontato i risultati per chiave primaria. La soluzione locale ha
sbagliato almeno un campo per 63 clienti. L'identificativo dell'ultima fattura era corretto per tutti e 75.
La soluzione della piattaforma ha restituito tutti i valori attesi. Questi sono i totali delle stesse righe.

| Voce | Atteso | Strata | DeepSeek API | Clienti con errore locale |
| --- | ---: | ---: | ---: | ---: |
| Fatture conteggiate | 171 | 64 | 171 | 46 |
| Fatturato | 4.259 | 1.518 | 4.259 | 46 |
| Incassi netti | 205 | −70 | 205 | 62 |
| Crediti da riscuotere | 7.258 | 1.920 | 7.258 | 59 |

In una copia della risposta locale abbiamo aggiunto `values()` sulla chiave del cliente o della fattura
prima di `annotate()` nelle sette sottoquery di aggregazione. A quel punto sono passati tutti e dieci i
controlli. La risposta originale ha ottenuto **5/10**.

Per [le prenotazioni di magazzino](../../benchmarks/cases/02/test.py) entrambe le risposte hanno
superato tutti e dieci i gruppi di controlli. La soluzione locale ha richiesto il blocco sulla riga dell’azienda
prima di leggere le prenotazioni, poi sulle giacenze in ordine di codice articolo. Ha registrato la
notifica con `transaction.on_commit`. Per 48 articoli ha eseguito tre SELECT, un UPDATE e un INSERT.
Su SQLite abbiamo verificato le richieste di blocco e l'ordine delle query. La prova non misura
quanto attenderebbe una scrittura concorrente su PostgreSQL.

Per [l'attenzione per segmento](../../benchmarks/cases/05/test.py), tutte e dieci le verifiche locali
si sono fermate sulla stessa riga. TensorFlow 2.21 ha restituito `AttributeError` su `tf.log`. Su una
copia della risposta, la sola sostituzione con `tf.math.log` ha fatto passare nove gruppi. Con valori
vicini a ±10.000, il calcolo dei pesi con `exp(score - log_z)` perdeva precisione in float32. L'errore
assoluto massimo sul risultato aggregato era 0,00050354. Dividendo gli esponenziali stabilizzati per la
loro somma nel segmento è passato anche l'ultimo controllo. Entrambe le correzioni sono successive alla
valutazione. La risposta locale conserva **0/10**. La piattaforma ha superato i dieci gruppi al primo
tentativo.

Per [l'attenzione su sequenze impacchettate](../../benchmarks/cases/07/test.py), il codice locale
verificava che `q`, `k` e `v` avessero tre dimensioni ciascuno, poi cercava di leggerne quattro. Ha
respinto tutti gli input validi. L'unico punto viene dalla prova sugli argomenti non validi. Su una
copia della risposta, cambiando da 3 a 4 i tre controlli sulla stessa riga, sono passati tutti e dieci i
gruppi. Il voto originale resta **1/10**.

L'API elencava `deepseek-flash` come DeepSeek-V4.1-Flash senza indicare una revisione 1214 precisa.
Ogni coppia di richieste aveva la stessa impronta prima della sostituzione del nome del modello
sulla piattaforma. Abbiamo usato il livello **Max**, un solo tentativo, nessuno strumento e nessun
turno di correzione. Il [programma di prova](../../benchmarks/README.md#what-we-measured) ha mantenuto
la stessa data e gli stessi limiti di uscita per entrambe le versioni. Questi punteggi riguardano le
risposte ottenute. Da soli non permettono di separare l'effetto della quantizzazione, delle modifiche
al modello e delle differenze tra i due servizi.

## Cosa abbiamo imparato

### 1. Misurare il tempo fino al codice

Il 97,8% dei token generati da Strata è servito al ragionamento. Tra il primo token e l'inizio
della risposta possono passare minuti. Nella tabella entrambi i tempi partono dall'invio della richiesta
da parte del programma che la inoltra. Il prefill indica il tempo di lettura del prompt misurato dal
motore. La piattaforma non espone tempi interni equivalenti.

| Prova | Prompt | Riutilizzati | Prefill (s) | Primo token (s) | Inizio risposta (s) | Generati | Ragionamento |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01 | 942 | 0 | 10,332 | 10,34 | 2.864,88 | 60.289 | 59.213 |
| 02 | 1.079 | 0 | 10,864 | 10,88 | 3.742,14 | 78.245 | 77.629 |
| 03 | 1.018 | 0 | 11,001 | 11,01 | 2.356,47 | 50.768 | 49.577 |
| 04 | 1.000 | 0 | 10,432 | 10,45 | 2.222,10 | 47.519 | 46.257 |
| 05 | 893 | 0 | 10,678 | 10,69 | 2.985,45 | 61.925 | 61.075 |
| 06 | 946 | 0 | 10,567 | 10,58 | 3.376,99 | 70.553 | 69.384 |
| 07 | 962 | 0 | 10,982 | 10,99 | 3.384,82 | 70.901 | 69.546 |
| 08 | 995 | 0 | 11,041 | 11,05 | 2.968,08 | 62.398 | 60.177 |
| 09 | 1.029 | 0 | 10,621 | 10,64 | 1.733,20 | 36.228 | 34.658 |
| 10 | 1.007 | 0 | 10,498 | 10,51 | 1.212,61 | 25.340 | 24.442 |

Strata ha letto 9.871 token nuovi in 107,015 secondi, cioè **92,24 token/s**.
Il decode ha richiesto 27.194,918 secondi per 564.166 token del motore. Dividiamo
la somma dei token per il tempo totale di ogni fase. In una prova separata la lettura di un prompt nuovo
da 4.096 token ha richiesto 17,328 secondi (236,38 token/s). Contano sia la lunghezza sia il riuso.
Il turno locale più lungo ha occupato 79.324 dei 1.048.576 token di contesto. Questa prova misura
richieste brevi seguite da risposte lunghe.

### 2. Contare le proposte accettate

DSpark ha proposto 449.690 token. Il modello principale ne ha accettati 258.993
(57,6%). La verifica usa ancora i sei esperti instradati per layer. Le [prove brevi](OPTMIZATION.it.md)
includono il motore originale con MTP spento e acceso. Su quelle richieste abbiamo misurato intervalli
di generazione più brevi con compiti diversi.

### 3. Controllare le due schede durante la generazione

Abbiamo campionato il sistema con Threadripper 1920X ogni due secondi durante le prove locali.
CUDA 0 ospitava i layer 0–19, la visione e DSpark. CUDA 1 ospitava i layer 20–39 e la proiezione finale Q6_K.
All'avvio le schede ospitavano 894 e 1.084 esperti residenti, compresi i 24 di DSpark.
Il [profilo](../DEEPSEEK41.md) assegna i pesi iniziali alla VRAM. Il router sceglie gli esperti per ogni token.

| Durante il decode | CUDA 0 | CUDA 1 |
| --- | ---: | ---: |
| Memoria media occupata (MiB) | 15.682 | 15.656 |
| Utilizzo medio della GPU | 59,8% | 50,2% |
| Potenza media della scheda (W) | 63,8 | 70,5 |
| Temperatura massima (°C) | 52 | 58 |

Su 13.274 campioni, la CPU è stata usata in media al 58,4%. Sono rimasti disponibili
almeno 17,28 GiB di RAM. L'NVMe ha letto in media 2,95 MB/s e scritto
0,01 MB/s. Le misure includono gli altri processi della macchina. Il lavoro di CPU e GPU
può sovrapporsi. La percentuale di utilizzo da sola non dice quanto si possa accelerare ogni token.

### 4. Mantenere stabile il prefisso

#### Riprendere un turno interrotto

Abbiamo [interrotto lo stream](../../terminal/tools/check_resume.py) dopo otto frammenti di testo e
modificato l'ultima istruzione. Con la stessa immagine Strata ha riutilizzato **1.510 token su 1.526**
e ha letto gli ultimi 16 in 613,9 ms. Cambiando l'immagine da rossa a blu è cambiata
anche la risposta. Strata ha riletto tutti i 1.526 token in 10,141 secondi. Il prefisso tiene
conto del contenuto e della posizione dell'immagine. Un riavvio azzera i punti di ripresa. Questa prova HTTP è
separata dai dieci compiti con OpenCode.

[Installazione](../INSTALL.md) · [Ottimizzazioni](OPTMIZATION.it.md) · [Passaggio allo Xeon](../XEON_E5_2680_V4.md)
