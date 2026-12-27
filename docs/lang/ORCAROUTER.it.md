# DeepSeek-V4.1-Flash-1214 Abliterated

[English](../ORCAROUTER.md) · [Scheda del modello](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF)

OrcaRouter pubblica due varianti GGUF di un modello modificato per ridurre i rifiuti. Abbiamo scelto
**Mix-128G** per un Threadripper 1920X con 128 GiB di RAM, un NVMe da 512 GB e due RTX 4060 Ti da 16 GiB.
I pesi esclusa la tabella Engram occupano 114,0 GB. Per le stesse parti Mix-256G richiede 235,8 GB.

**Prima di scaricare i file**, tieni presente che il [Terminale di questo repository](../../terminal/strata.py)
controlla i file e il tokenizer di GSQ-RCO. Cambiare solo `STRATA_MODEL_DIR` non basta per passare a Mix-128G.
Questa guida descrive la build locale separata usata nelle prove qui sotto.

## Quali file tenere

[Richiedi l'accesso su Hugging Face](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF)
e usa la [revisione che abbiamo controllato](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF/tree/5eb4c98642af002456366f559d3b27419d2cc53b).
I sei file occupano **225.543.491.520 byte** (210,05 GiB), visione compresa.

| File | Contenuto | Spazio |
| --- | --- | ---: |
| `Mix-128G/`, parti 1, 3, 4 e 5 | Tokenizer, template della chat e pesi principali | 106,148 GiB |
| `Mix-128G/`, parte 2 | Tabella Engram IQ4_NL per i layer 1 e 14 | 103,000 GiB |
| `mmproj-DeepSeek-V4.1-Flash-1214-abliterated-BF16.gguf` | Proiettore per le immagini | 0,905 GiB |

Tieni insieme le cinque parti. Il motore legge le righe Engram che servono dalla parte 2 sul disco NVMe.
Non occorrono file safetensors separati. Usa il proiettore di OrcaRouter e il template della chat della
parte 1. La modifica al modello riguarda anche l'ingresso delle immagini. La matrice di importanza serve
per la quantizzazione. DSpark è assente.

Per controllare i file dalla cartella del repository, imposta `weights` sulla cartella che contiene
`Mix-128G/` e il proiettore. Il comando legge una volta i sei file.

```sh
weights=/percorso/orcarouter
(cd "$weights" && sha256sum --check -) < docs/orcarouter-mix-128g.sha256
```

## Impostazioni del server

Il server locale elenca un solo modello, `deepseek-v4.1-flash-1214-abliterated-mix-128g`.
[Controlla l'ID del modello](../INSTALL.md#connect-a-coding-tool) prima di collegare un client.
La singola sessione ha 1.048.576 token di contesto. Il ragionamento parte da **Max**. Ragionamento
e risposta condividono fino a 393.216 token nello spazio lasciato dal prompt. Il prefill usa blocchi
da 8.192 token. MTP è spento.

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

## Cosa abbiamo verificato sulle due schede

CUDA 0 gestisce i layer 0–19 e la visione. CUDA 1 gestisce i layer 20–39 e la proiezione finale.
Durante il decode la scheda che esegue il layer può affidare all'altra un quarto delle righe di tre
proiezioni di attenzione. La build locale accetta Q4_K per `attn_q_b` e
`attn_output_b` e Q5_K per `attn_output_a`. La [ripartizione delle righe in questo repository](../../engine/src/dsv41/ds4_model.cu)
accetta solo Q5_K.

Abbiamo eseguito le 120 proiezioni con i pesi scaricati e input sintetici, alternando la scheda che
calcola i primi tre quarti delle righe. Tutti i 3.686.400 valori in uscita coincidono bit per bit con
quelli calcolati su una sola scheda. La prova verifica la ripartizione del lavoro. Per misurare la velocità
di generazione e la qualità delle risposte servono prove separate.

[Come abbiamo diviso le righe e verificato il risultato](OPTMIZATION.it.md#come-dividere-le-proiezioni-di-attenzione)

## Quanto cambia con la quantizzazione

Le [misure di OrcaRouter](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF)
confrontano le due varianti con il modello abliterated non quantizzato su 32 finestre di 2.048 token
di WikiText-2.

| Variante | Bit per peso degli esperti instradati | Stesso token più probabile | Aumento della perplessità |
| --- | ---: | ---: | ---: |
| Mix-128G | 1,59 | 79,58% | 44,4% |
| Mix-256G | 3,36 | 93,17% | 3,8% |

OrcaRouter segnala che il ragionamento lungo e la matematica risentono particolarmente della compressione
in Mix-128G. Per Python conviene controllare i programmi generati con i test. I [tempi di OpenCode](LEZIONI.it.md)
in questo repository sono stati misurati con GSQ-RCO IQ2_XXS.
