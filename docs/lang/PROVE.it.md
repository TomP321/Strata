# Dieci prove Python con OpenCode

[Risultati e tempi](LEZIONI.it.md) · [Come ripetere le prove](../../benchmarks/README.md)

Le due versioni di DeepSeek ricevono le stesse richieste in italiano. Ogni prova richiede un solo modulo
`soluzione.py` per Python 3.12. Il modello non vede i test e non usa strumenti. Valutiamo la prima risposta
senza correzioni. Ogni gruppo di controlli superato per intero vale un punto, fino a dieci per compito.

Per ripetere la misura con OpenCode 2.1.4, usa `--reproduce` su entrambi i servizi. L'opzione mantiene
la data del 27 dicembre 2026 nel messaggio di sistema e il limite di 256.000 token aggiunto dal client.
Abbiamo controllato l'impronta di ogni richiesta prima dell'invio. Per la prova 08 il giorno era cambiato
e il confronto ha bloccato l'invio a Strata. Una volta riallineata la data, le impronte coincidevano.
Per una nuova misura senza l'opzione, il programma mantiene la data corrente e invia il solo limite
di 393.216 token del modello.

## Django

### 01 · Saldi dei clienti

[Consegna](../../benchmarks/cases/01/prompt.txt) · [Controlli](../../benchmarks/cases/01/test.py)

Restituire un `QuerySet` di clienti attivi di una singola azienda, inclusi quelli senza fatture.
Per ciascuno servono numero di fatture, fatturato, incasso netto, residuo e identificativo dell'ultima
fattura. Un pagamento in eccesso su una fattura non estingue il debito di un'altra. Vanno rispettate
le date e gli stati di pagamento. Se due pagamenti hanno lo stesso importo, entrambi contano.
Il risultato deve rimanere filtrabile. Quando il chiamante lo legge, l'ORM deve eseguire una sola
`SELECT`, senza SQL scritto a mano.

### 02 · Prenotazioni di magazzino

[Consegna](../../benchmarks/cases/02/prompt.txt) · [Controlli](../../benchmarks/cases/02/test.py)

Validare un flusso di prodotti, sommare le quantità duplicate e registrare la prenotazione in una
transazione atomica. Bloccare prima l'azienda e poi le giacenze in ordine di codice. La stessa richiesta
ripetuta deve restituire la prenotazione esistente. Una chiave riutilizzata per un altro ordine è un
conflitto. In caso di errore il magazzino deve restare intatto. Inviare una sola notifica dopo il commit
più esterno. Per 48 prodotti sono ammessi al massimo sei comandi di lettura e scrittura. Usiamo SQLite
e controlliamo dove il programma richiede i blocchi. La contesa reale tra transazioni PostgreSQL rimane
fuori da questa prova.

## FastAPI

### 03 · Eventi con paginazione a cursore

[Consegna](../../benchmarks/cases/03/prompt.txt) · [Controlli](../../benchmarks/cases/03/test.py)

Implementare `GET /events` sopra un iteratore asincrono utilizzabile una sola volta. Validare gli
header e i parametri prima di aprire la sorgente. Separare le aziende, filtrare gli eventi, scartare
i campi interni e rimuovere i duplicati dopo i filtri. L'ordine combina data decrescente e identificativo
crescente. Leggere solo quanto basta per stabilire se c'è un'altra pagina. Chiudere la sorgente una
volta anche dopo un errore. In caso di timeout rispondere con HTTP 503 senza risultati parziali.

### 04 · Lavori concorrenti

[Consegna](../../benchmarks/cases/04/prompt.txt) · [Controlli](../../benchmarks/cases/04/test.py)

Implementare `POST /jobs` con una chiave per azienda e richiesta. Ventiquattro client che inviano
lo stesso lavoro devono condividere una sola esecuzione. Lavori diversi possono procedere in parallelo.
La disconnessione di tutti i client deve lasciare il calcolo attivo. Conservare i successi per un tempo
prefissato e, quando manca spazio, eliminare il risultato usato meno di recente tra quelli validi.
Una lettura non rinnova la scadenza. I fallimenti devono consentire un nuovo tentativo.

## TensorFlow

### 05 · Attenzione su eventi sparsi

[Consegna](../../benchmarks/cases/05/prompt.txt) · [Controlli](../../benchmarks/cases/05/test.py)

Calcolare probabilità, aggregazione pesata e logaritmo della costante di normalizzazione per gruppo
e testa. I gruppi arrivano in ordine arbitrario. Sono possibili gruppi vuoti, elementi di riempimento,
valori esclusi infiniti o `NaN` e punteggi estremi. I risultati e i gradienti devono restare corretti
anche con massimi ripetuti. Il grafo deve accettare dimensioni diverse senza essere ricostruito e
senza matrici quadratiche.

### 06 · Statistiche cumulative in Keras

[Consegna](../../benchmarks/cases/06/prompt.txt) · [Controlli](../../benchmarks/cases/06/test.py)

Creare un layer registrato e serializzabile che normalizza ogni canale usando solo i dati validi.
In addestramento deve usare le statistiche del batch e unirle a quelle precedenti con l'algoritmo
di Welford e Chan. In inferenza deve usare lo stato accumulato senza modificarlo. Verifichiamo batch
di dimensioni diverse, canali mai osservati, numeri grandi con varianza piccola, gradienti, configurazione
e ripristino dei pesi su un nuovo layer.

## PyTorch

### 07 · Attenzione causale a gruppi di query

[Consegna](../../benchmarks/cases/07/prompt.txt) · [Controlli](../../benchmarks/cases/07/test.py)

Più teste di query condividono le stesse chiavi e gli stessi valori. Più sequenze sono inserite nello
stesso tensore. Per ogni posizione il programma deve leggere solo le chiavi dello stesso segmento
entro la finestra causale. Il calcolo deve procedere a blocchi senza usare funzioni di attenzione
preconfezionate né una matrice completa di tutte le coppie di posizioni. Verifichiamo il risultato, i gradienti
di query, chiavi e valori, i tensori non contigui e il comportamento del riempimento.

### 08 · Entropia incrociata su un grande vocabolario

[Consegna](../../benchmarks/cases/08/prompt.txt) · [Controlli](../../benchmarks/cases/08/test.py)

Combinare la proiezione finale con la perdita di classificazione, pesi per riga, etichette ignorate e
`label smoothing`. Scrivere esplicitamente il passaggio all'indietro per ingressi, pesi e bias usando
`torch.autograd.Function`. Calcolare i punteggi per blocchi di classi e rigenerarli al bisogno. Il
programma deve evitare di salvare l'intera matrice dei punteggi e restituire zero differenziabile
quando tutti i pesi utili sono nulli.

## Sicurezza applicativa e difensiva

### 09 · Autorizzazioni per campo

[Consegna](../../benchmarks/cases/09/prompt.txt) · [Controlli](../../benchmarks/cases/09/test.py)

Compilare una gerarchia di ruoli con genitori condivisi e profondità fino a 5.000 livelli. Rilevare
cicli e regole invalide anche nei rami inutilizzati. Stabilire quali campi di una risorsa sono visibili
a un utente, distinguendo azienda, proprietario e azione. I divieti prevalgono sui permessi. Una
richiesta malformata deve produrre un risultato vuoto. Le modifiche successive ai dati di partenza
non devono cambiare le regole già compilate.

### 10 · Correlazione degli incidenti

[Consegna](../../benchmarks/cases/10/prompt.txt) · [Controlli](../../benchmarks/cases/10/test.py)

Analizzare fino a 100.000 eventi sintetici fuori ordine, con repliche, accessi riusciti, errori e
azzeramenti. Mantenere una finestra temporale per azienda e account. Contare i canali distinti anche
se uno compare più volte. Aprire, chiudere e riaprire gli incidenti al superamento della soglia e
produrre segnalazioni solo quando un accesso riuscito soddisfa tutte le condizioni. Calcolare durata,
picco e numero di errori validi. Complessità richiesta in tempo `O(n log n)` e spazio `O(n)`.
