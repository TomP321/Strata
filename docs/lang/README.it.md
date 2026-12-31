<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../app/host/public/brand/strata-lockup-dark.svg">
    <img src="../../app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Esegui DeepSeek V4.1 Flash sul tuo computer.</h3>
<p align="center">Backend Python, cybersecurity e sviluppo di modelli AI.</p>

<p align="center">
  <a href="#modello">Modello</a> · <a href="#mappa-degli-esperti">Mappa degli esperti</a> · <a href="#installazione"><b>Installazione</b></a> ·
  <a href="../hardware/README.it.md">Hardware</a> · <a href="../optimizations/README.it.md">Ottimizzazioni</a> ·
  <a href="#strumenti">Strumenti</a> ·
  <a href="#guida">Guida</a> · <a href="#sostieni-strata">Sostieni Strata</a>
</p>

<p align="center">
  <a href="#installazione"><img src="https://img.shields.io/badge/Linux-CUDA-0ab887" alt="Linux, CUDA"></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/github/license/TomP321/Strata" alt="Licenza MIT"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sostieni Strata su GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Sostieni Strata su Buy Me a Coffee"></a>
</p>

<p align="center"><sub><a href="../../README.md">English</a> · <b>Italiano</b></sub></p>

**L’obiettivo è ridurre al minimo la perdita di qualità dovuta alla quantizzazione** per chi sviluppa
backend Python, si occupa di cybersecurity o addestra modelli AI. Abbiamo scelto come casi d’uso Django e
FastAPI, l’analisi delle minacce e la difesa, il pre-training, il post-training e il fine-tuning con PyTorch
e TensorFlow.

Questa versione indipendente di [Strata](https://github.com/Niko1221/Strata) esegue in locale un solo modello,
**DeepSeek-V4.1-Flash-1214 Abliterated**. Usa la base Mix-128G di OrcaRouter, alcuni esperti di Mix-256G
e le tabelle Engram originali di DeepSeek. La [mappa degli esperti](#mappa-degli-esperti) mostra quali pesi
abbiamo sostituito.

## Modello

<details>
<summary><img src="../media/models/deepseek.svg" width="22" alt="" align="middle"> &nbsp;<b>DeepSeek-V4.1-Flash-1214 Abliterated</b> · File e impostazioni</summary>

| Fornitore | File | Spazio |
| --- | --- | ---: |
| **OrcaRouter · Mix-128G** | Parti 1, 3, 4 e 5 · proiettore BF16 | 107,05 GiB |
| **OrcaRouter · Mix-256G** | 40 esperti condivisi e 398 instradati | 6,89 GiB |
| **DeepSeek · Engram** | Due tabelle MXFP8 originali | 189,13 GiB |
| **ISTA-DASLab · DSpark** | MXFP4 · 1 predittore di bozze | 7,92 GiB |

**310,99 GiB su disco** per i nove file, 333.920.631.368 byte in tutto. Una sessione, fino a 1.048.576 token di contesto e 393.216 token fra ragionamento e risposta, entro lo spazio lasciato dal prompt. Ragionamento **Max**, MTP attivo.

Il Terminale legge dall'NVMe le righe delle [tabelle Engram originali di DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) quando servono ai layer 1 e 14. Le immagini passano sulla prima scheda attraverso il proiettore BF16 dello stesso checkpoint Abliterated del modello principale.

DSpark è un *predittore di bozze* che ISTA-DASLab pubblica a parte. I suoi tre blocchi aggiuntivi girano sulla prima GPU e ognuno sceglie 3 dei suoi 128 esperti. Il modello principale di OrcaRouter verifica le sue proposte. Il server elenca un solo modello.

In ogni layer il router F32 sceglie sei esperti su 384 per token. Lavora anche un esperto condiviso.
La [guida al modello](ORCAROUTER.it.md) riporta i formati dei pesi. La [guida all’hardware](../hardware/README.it.md)
mostra come le due schede si dividono il lavoro.

[Scheda del modello](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF) · [Predittore DSpark](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF#speculative-decoding) · [DeepSeek originale a monte](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [Come è configurato il modello](../DEEPSEEK41.md) · [Impronte SHA-256](../orcarouter-mix-128g.sha256)

</details>

## Mappa degli esperti

**398 esperti instradati e tutti i 40 condivisi** usano le matrici gate, up e down di Mix-256G.
Gli altri 14.962 esperti instradati mantengono i pesi di Mix-128G. I rombi blu indicano gli 11 ID
scelti sui campioni di sviluppo AI. I cerchi viola indicano i 10 scelti sui campioni di cybersecurity.
I quadrati marroni indicano i 51 emersi durante le revisioni di codice Python. Questi 51 usano MXFP4
per tutte e tre le matrici. I triangoli rossi indicano sei ID frequenti nelle due revisioni e in due
richieste per scrivere un Transformer. I quattro gruppi sono compresi nei 398.

[![Mappa per layer e GPU. In verde i pesi Mix-256G. La S indica l’esperto condiviso.](../media/expert-map.svg)](ESPERTI.it.md)

[Tutti gli ID e i formati](ESPERTI.it.md) · [Scarica la mappa interattiva](../experts.html) · [Come abbiamo scelto gli esperti](../optimizations/README.it.md#come-abbiamo-scelto-gli-esperti)

## Installazione

### App da terminale

Controlla l’[hardware](../hardware/README.it.md) e prepara gli [strumenti di compilazione](../INSTALL.md#what-you-need).
L’installazione compila il motore e prepara il Terminale. Il modello si scarica a parte.

<details open>
<summary><b>Comandi di installazione</b></summary>

```sh
git clone https://github.com/TomP321/Strata.git
cd Strata
./setup.sh
```

**Hai già i file?** Indica la [cartella dei nove file](../INSTALL.md#put-the-files-together). Se hai già Mix-128G, il programma può riusare i file nella stessa cartella e scaricare solo quelli mancanti.

```sh
export STRATA_MODEL_DIR=/percorso/dei/modelli/deepseek41-orcarouter
```

**Primo download?** [Chiedi l'accesso](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF) ai file di OrcaRouter su Hugging Face, poi esegui il comando una volta. Se non hai indicato una cartella, i file andranno in `models/deepseek41-orcarouter/` nel repository.

```bash
read -rsp "Token di lettura Hugging Face " HF_TOKEN && echo
HF_TOKEN="$HF_TOKEN" terminal/.venv/bin/python terminal/tools/strata_weights.py --download
unset HF_TOKEN
```

**Avvia il server.** Lascia aperto il terminale.

```sh
terminal/strata check
terminal/strata serve
```

</details>

Apri [la chat](http://127.0.0.1:8080/) o esegui **`terminal/strata-chat`** in un secondo terminale. Con `/immagine percorso` alleghi una foto. Con `/aiuto` vedi gli altri comandi. Puoi anche [avviare tutto con **`strata-chat`**](../INSTALL.md#start-with-strata-chat).

**Due macchine, una conversazione.** `terminal/strata serve` usa le due schede di questa macchina.
Con la stessa installazione su una seconda macchina, esegui `terminal/strata combined --first-stage utente@prima`
su quella che serve la chat. [Configura la modalità combinata](../INSTALL.md#run-one-session-on-two-machines),
[attivala all’avvio](../INSTALL.md#keep-the-combined-server-running)
oppure leggi [come si dividono il lavoro le quattro schede](../optimizations/README.it.md#una-sessione-su-quattro-schede).

## Strumenti

Usa **OpenCode** o un altro client compatibile con le API OpenAI su `http://127.0.0.1:8080/v1`. Il Terminale elenca un solo modello, `deepseek-v4.1-flash-1214-abliterated-mix-128g`. [Collega il tuo client](../INSTALL.md#connect-a-coding-tool).

## Guida

[Aggiorna l’installazione](../INSTALL.md#upgrade-from-an-earlier-release) · [Risoluzione dei problemi](../INSTALL.md#troubleshooting) · [Segnala un problema](https://github.com/TomP321/Strata/issues) · [Come funziona](../DEEPSEEK41.md) · [Prefill, decode e riuso](LEZIONI.it.md)

## Sostieni Strata

[Strata](https://github.com/Niko1221/Strata) è gratuito e open source. Puoi sostenere il progetto originale su [GitHub Sponsors](https://github.com/sponsors/Niko1221) o [Buy Me a Coffee](https://buymeacoffee.com/strataengine).

[Crediti](../../NOTICE.md) · [Licenza MIT](../../LICENSE)
