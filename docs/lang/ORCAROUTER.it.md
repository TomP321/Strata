# DeepSeek-V4.1-Flash-1214 Abliterated

[English](../ORCAROUTER.md) · [Scheda del modello](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF)

Questa versione di Strata usa **Mix-128G** su un Threadripper 1920X con 128 GiB di RAM, un NVMe da 512 GB
e due RTX 4060 Ti da 16 GiB. OrcaRouter ha modificato il modello per ridurre i rifiuti. Le risposte
dipendono comunque dalla richiesta, dal formato della conversazione e dai pesi.

## Quali file tenere

[Richiedi l'accesso](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF)
e segui la [guida all'installazione](../INSTALL.md#put-the-files-together). L'[elenco dei file](../../terminal/recipe/weights.json)
riporta la revisione, la dimensione e lo SHA-256 di ciascun file. I sette file occupano **234.049.771.552 byte**
(217,98 GiB) sul disco.

| File | Contenuto | Dimensione |
| --- | --- | ---: |
| Parti 1, 3, 4 e 5 | Tokenizer, formato della conversazione e pesi principali | 106,148 GiB |
| Parte 2 | Tabella Engram IQ4_NL dei layer 1 e 14 | 103,000 GiB |
| Proiettore BF16 di OrcaRouter | Immagini | 0,905 GiB |
| [DSpark di ISTA-DASLab](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF#speculative-decoding) | Predittore MXFP4 per MTP | 7,922 GiB |

Metti le cinque parti e il proiettore nella stessa cartella. Il motore legge dalla parte 2 sull'NVMe
le righe di Engram che servono. Nella sottocartella `dspark/` basta il predittore. Strata lo usa
per proporre i token e li verifica con Mix-128G. Il server elenca solo il modello principale.

Per verificare i file dalla cartella del repository, imposta `weights` sulla cartella che contiene la parte 1.
Il comando legge una volta i sette file.

```sh
weights=/percorso/deepseek41-orcarouter
(cd "$weights" && sha256sum --check -) < docs/orcarouter-mix-128g.sha256
```

## Impostazioni del server

[Collega il client](../INSTALL.md#connect-a-coding-tool) a `deepseek-v4.1-flash-1214-abliterated-mix-128g`.
Una sessione ha 1.048.576 token di contesto. Il ragionamento parte da **Max**. Ragionamento e risposta
condividono fino a 393.216 token nello spazio lasciato dal prompt. Il prefill usa blocchi da 8.192 token.

## Quali esperti lavorano

Ciascuno dei 40 layer ha 384 esperti instradati. Il router ne sceglie sei per token. Lavora anche un esperto
condiviso. Abbiamo letto i formati dalle intestazioni GGUF. La numerazione dei layer parte da zero.

| Gate e up degli esperti instradati | Down | Layer | Totale |
| --- | --- | --- | ---: |
| IQ1_S | IQ1_S | 0–7, 9–18, 20, 22–24, 27, 29, 32, 34–36, 38–39 | 30 |
| IQ1_M | IQ1_S | 8, 21, 31 | 3 |
| IQ1_S | IQ1_M | 19, 26, 30, 37 | 4 |
| IQ1_S | IQ2_XXS | 25, 33 | 2 |
| IQ1_M | IQ2_XXS | 28 | 1 |

Delle 120 matrici degli esperti instradati, 105 usano IQ1_S, 12 IQ1_M e tre IQ2_XXS. Il router è F32.
Le tre matrici dell'esperto condiviso usano Q5_K in ogni layer. Gli embedding dei token usano Q4_K e
la proiezione finale usa Q6_K.

CUDA 0 ospita i layer 0–19, i tre blocchi di DSpark e la visione. CUDA 1 ospita i layer 20–39 e la proiezione
finale. Il [profilo degli esperti](../../terminal/recipe/expert-scores.json) aiuta a scegliere i pesi da tenere
su ciascuna scheda. Il router continua a decidere quali esperti eseguire. Vedi la [tabella dei layer](../../terminal/recipe/layers.csv)
e le [misure](OPTMIZATION.it.md).

## Quanto cambia con la quantizzazione

[OrcaRouter](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF#pick-a-build)
ha confrontato Mix-128G con una conversione senza perdite dello stesso modello modificato su 32 finestre
da 2.048 token di WikiText-2. Il token successivo più probabile coincide nel **79,58%** dei casi.
La perplessità sale del **44,4%**. Questi dati riguardano la previsione del testo su quel campione.
Per Python vedi i [dieci compiti con OpenCode](LEZIONI.it.md) e i [controlli eseguiti](../../benchmarks/README.md).
