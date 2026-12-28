# DeepSeek-V4.1-Flash-1214 Abliterated

[English](../ORCAROUTER.md) · [Scheda del modello](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF)

Strata usa la base Mix-128G, gli [esperti selezionati di Mix-256G](ESPERTI.it.md) e le due
tabelle Engram originali di DeepSeek. Vedi la [macchina usata](../hardware/README.it.md).
OrcaRouter ha modificato il modello per ridurre i rifiuti. Le risposte
dipendono comunque dalla richiesta, dal formato della conversazione e dai pesi.

## Quali file tenere

[Richiedi l'accesso](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF)
e segui la [guida all'installazione](../INSTALL.md#put-the-files-together). L'[elenco dei file](../../terminal/recipe/weights.json)
riporta la revisione, la dimensione e lo SHA-256 di ciascun file. I nove file occupano **333.841.280.392 byte**
(310,91 GiB) sul disco.

| File | Contenuto | Dimensione |
| --- | --- | ---: |
| Parti 1, 3, 4 e 5 | Tokenizer, formato della conversazione e pesi principali | 106,148 GiB |
| Matrici scelte da Mix-256G | 40 esperti condivisi e 392 instradati | 6,811 GiB |
| [Layer 1 e 14 di DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Tabelle Engram MXFP8 originali | 189,127 GiB |
| Proiettore BF16 di OrcaRouter | Immagini | 0,905 GiB |
| [DSpark di ISTA-DASLab](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF#speculative-decoding) | Predittore MXFP4 per MTP | 7,922 GiB |

Tieni le quattro parti principali e il proiettore BF16 nella stessa cartella. I due file Engram originali
vanno in `engram-1214-mxfp8/`. Il motore legge solo le righe richieste e i rispettivi fattori di scala E8M0.
Le proiezioni gate e key/value restano quelle di OrcaRouter.

Usa il proiettore BF16 del [checkpoint Abliterated](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF).
OrcaRouter ha modificato la proiezione in ingresso delle immagini e i marcatori visivi. Il file GGUF
contiene 32 blocchi visivi e conserva i pesi del proiettore in BF16 e i bias in F32.

Lascia il [file DSpark](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF#speculative-decoding)
in `dspark/`. Contiene i tre blocchi predittivi di DeepSeek 1214. In ciascun blocco lavorano un esperto
condiviso e tre dei suoi 128 esperti instradati. I pesi degli esperti instradati conservano il formato
MXFP4 originale. Le matrici dei condivisi sono in BF16. Il file Mix-256G modifica solo i 40 layer
principali. Strata verifica ogni proposta con il modello principale e il server elenca un solo modello.

Per verificare i file dalla cartella del repository, imposta `weights` sulla cartella che contiene la parte 1.
Il comando legge una volta i nove file.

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
La prima tabella riguarda i 14.968 esperti instradati che mantengono i pesi Mix-128G.

| Gate e up degli esperti instradati | Down | Layer | Totale |
| --- | --- | --- | ---: |
| IQ1_S | IQ1_S | 0–7, 9–18, 20, 22–24, 27, 29, 32, 34–36, 38–39 | 30 |
| IQ1_M | IQ1_S | 8, 21, 31 | 3 |
| IQ1_S | IQ1_M | 19, 26, 30, 37 | 4 |
| IQ1_S | IQ2_XXS | 25, 33 | 2 |
| IQ1_M | IQ2_XXS | 28 | 1 |

Gli [ID selezionati](../../terminal/recipe/layers.csv) usano i seguenti pesi Mix-256G.
L'[elenco degli intervalli](../../terminal/recipe/experts-256g.csv) riporta file, posizione, lunghezza,
tipo e SHA-256 di ciascuna matrice. Servono 1.296 letture per raccogliere gate, up e down dei 432 esperti.

| Gate e up dei selezionati | Down | Esperti |
| --- | --- | ---: |
| IQ3_XXS | IQ3_XXS | 97 |
| MXFP4 | MXFP4 | 121 |
| IQ3_XXS | MXFP4 | 51 |
| IQ3_XXS | IQ3_S | 46 |
| IQ2_S | IQ3_XXS | 45 |
| IQ3_XXS | IQ2_S | 16 |
| IQ3_S | MXFP4 | 8 |
| MXFP4 | IQ3_S | 8 |

I 40 condivisi usano Q6_K per gate e down e Q8_0 per up. Il router è F32.
Gli embedding dei token usano Q4_K e la proiezione finale usa Q6_K.

CUDA 0 ospita i layer 0–19, i tre blocchi di DSpark e la visione. CUDA 1 ospita i layer 20–39 e la proiezione
finale. Il [profilo degli esperti](../../terminal/recipe/expert-scores.json) aiuta a scegliere i pesi da tenere
su ciascuna scheda. Il router continua a decidere quali esperti eseguire. Vedi la [tabella dei layer](../../terminal/recipe/layers.csv)
e le [ottimizzazioni](../optimizations/README.it.md).
