# DeepSeek-V4.1-Flash-1214 su due RTX 4060 Ti da 16 GiB

[English](../LESSONS.md) · [Configurazione](../../terminal/recipe/deepseek-1214.json)

La [guida all’hardware](../hardware/README.it.md) mostra dove risiedono i pesi. La
[guida alle ottimizzazioni](../optimizations/README.it.md) segue il lavoro del motore dal routing alla verifica.

## Leggere un prompt

Controlla quanti token ha riutilizzato Strata. Dividi il numero di token nuovi per il tempo necessario
a leggerli. Se Strata riutilizza 1.510 token su 1.526, il prefill riguarda gli ultimi 16.
Dopo un riavvio deve rileggere il prefisso e lo stesso turno può richiedere più tempo.

## Generare una risposta

Per il decode, dividi il numero di token generati per il tempo di generazione. Misura a parte
l'attesa del primo token. Con il livello Max il modello può dedicare buona parte del turno al
ragionamento prima di iniziare la risposta.

DSpark propone i token. Il modello principale li verifica e mantiene un prefisso di ogni proposta.
Conta quanti ne accetta e misura l'intero tempo di decode, compreso il lavoro sulle proposte scartate.

## Controllare le due schede

CUDA 0 ospita i layer 0–19, la parte visiva e DSpark. CUDA 1 ospita i layer 20–39 e la proiezione
finale Q6_K. Il [profilo](../DEEPSEEK41.md) aiuta a distribuire i pesi in VRAM. Il router sceglie
gli esperti per ogni token. Intanto la CPU può elaborare altri esperti. Leggi insieme i tempi
della CPU e delle due GPU.

## Riprendere un turno interrotto

Abbiamo [interrotto lo stream](../../terminal/tools/check_resume.py) dopo otto frammenti di testo e
modificato l'ultima istruzione. Con la stessa immagine Strata ha riutilizzato **1.510 token su 1.526**
e ha letto gli ultimi 16 in 858,9 ms. Cambiando l'immagine da rossa a blu è cambiata
anche la risposta. Strata ha riletto tutti i 1.526 token in 10,998 secondi. Abbiamo eseguito la prova sulla [macchina di sviluppo](../hardware/README.it.md)
con il ragionamento disattivato per queste richieste. Il prefisso tiene conto del contenuto e della posizione dell'immagine. Un riavvio azzera i punti di ripresa.

[Installazione](../INSTALL.md) · [Ottimizzazioni](../optimizations/README.it.md) · [Passaggio allo Xeon](../XEON_E5_2680_V4.md)
