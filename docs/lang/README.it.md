<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../app/host/public/brand/strata-lockup-dark.svg">
    <img src="../../app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Esegui DeepSeek V4.1 Flash sul tuo computer.</h3>
<p align="center">Chat, codice e immagini, in locale.</p>

<p align="center">
  <a href="#modelli">Modelli</a> · <a href="#installazione"><b>Installazione</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#strumenti">Strumenti</a> ·
  <a href="#guida">Guida</a> · <a href="#sostieni-strata">Sostieni Strata</a>
</p>

<p align="center">
  <a href="#installazione"><img src="https://img.shields.io/badge/Linux-CUDA-0ab887" alt="Linux, CUDA"></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/github/license/TomP321/Strata" alt="Licenza MIT"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sostieni Strata su GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Sostieni Strata su Buy Me a Coffee"></a>
</p>

<p align="center"><sub><a href="../../README.md">English</a> · <b>Italiano</b></sub></p>

**Un modello su due schede da 16 GiB.** Usa DeepSeek-V4.1-Flash-1214 Abliterated in chat o con i tuoi strumenti di programmazione. Il Terminale di questa versione indipendente di [Strata](https://github.com/Niko1221/Strata) avvia la build Mix-128G di OrcaRouter con MTP attivo e legge le immagini sulla prima GPU. Non serve alcun servizio cloud.

## Modelli

<details>
<summary><img src="../media/models/deepseek.svg" width="22" alt="" align="middle"> &nbsp;<b>DeepSeek-V4.1-Flash-1214 Abliterated</b> · OrcaRouter Mix-128G</summary>

| Fornitore | File | Spazio |
| --- | --- | ---: |
| **OrcaRouter · Mix-128G** | 5 GGUF · 1 proiettore BF16 | 210,05 GiB |
| **ISTA-DASLab · DSpark** | MXFP4 · 1 predittore di bozze | 7,92 GiB |

**217,98 GiB su disco** per i sette file, 234.049.771.552 byte in tutto. Una sessione, fino a 1.048.576 token di contesto e 393.216 token fra ragionamento e risposta, entro lo spazio lasciato dal prompt. Ragionamento **Max**, MTP attivo.

Il secondo file GGUF contiene la tabella Engram IQ4_NL. Strata legge dall'unità NVMe le righe dei layer 1 e 14 quando servono. Le immagini passano dal proiettore BF16 abbinato di OrcaRouter sulla prima GPU. Il checkpoint originale DeepSeek-V4.1-Flash-1214 resta soltanto a monte. I suoi Engram safetensors e il suo proiettore non vengono mai caricati e non si usa alcun file `--engram` separato.

DSpark è un *predittore di bozze* che ISTA-DASLab pubblica a parte. I suoi tre blocchi aggiuntivi girano sulla prima GPU e ognuno sceglie 3 dei suoi 128 esperti. Il modello principale di OrcaRouter verifica le sue proposte. Il server elenca un solo modello.

I 40 layer sono divisi 20 e 20 fra le due schede. Ogni layer sceglie 6 dei suoi 384 esperti instradati per ogni token e usa un esperto condiviso. Gli esperti instradati usano in media 1,59 bit per peso. Le loro matrici gate e up usano IQ1_S in 36 layer e IQ1_M nei layer 8, 21, 28 e 31. Le loro matrici down usano IQ1_S in 33 layer, IQ1_M nei layer 19, 26, 30 e 37 e IQ2_XXS nei layer 25, 28 e 33. Gli esperti condivisi usano Q5_K e il router è F32. I layer si contano da zero.

Un profilo in sola lettura per italiano, Python, Django, FastAPI, Blender e mesh in STL, OBJ e glTF regola soltanto la collocazione degli esperti.

[Scheda del modello](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF) · [Predittore DSpark](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF#speculative-decoding) · [DeepSeek originale a monte](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [Come è configurato il modello](../DEEPSEEK41.md) · [Guida a Mix-128G](ORCAROUTER.it.md) · [Impronte SHA-256](../orcarouter-mix-128g.sha256)

</details>

## Installazione

### App da terminale

Su **Linux x86-64** con due RTX 4060 Ti, prepara gli [strumenti di compilazione](../INSTALL.md#what-you-need). L'installazione compila il motore e prepara il Terminale. Il modello si scarica a parte.

<details open>
<summary><b>Comandi di installazione</b></summary>

```sh
git clone https://github.com/TomP321/Strata.git
cd Strata
./setup.sh
```

**Hai già i file?** Indica la cartella che contiene i cinque GGUF. Tieni il proiettore nella stessa cartella e il predittore di bozze in `dspark/`.

```sh
export STRATA_MODEL_DIR=/percorso/dei/modelli/deepseek41-orcarouter
```

**Primo download?** [Chiedi l'accesso](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF) ai file di OrcaRouter su Hugging Face, poi esegui il comando una volta. Se non hai indicato una cartella, i file andranno in `models/deepseek41-orcarouter/` nel repository.

```bash
read -rsp "Token di lettura Hugging Face " HF_TOKEN && echo
HF_TOKEN="$HF_TOKEN" terminal/.venv/bin/python terminal/tools/strata_weights.py --download
unset HF_TOKEN
```

**Arrivi da una versione precedente?** Lascia i vecchi file dove sono. Questa versione legge solo la nuova cartella. Le [note di aggiornamento](../INSTALL.md#upgrade-from-an-earlier-release) spiegano il resto.

**Avvia il server.** Lascia aperto il terminale.

```sh
terminal/strata check
terminal/strata serve
```

</details>

Apri [la chat](http://127.0.0.1:8080/) o esegui **`terminal/strata-chat`** in un secondo terminale. Con `/immagine percorso` alleghi una foto. Con `/aiuto` vedi gli altri comandi. Puoi anche [avviare tutto con **`strata-chat`**](../INSTALL.md#start-with-strata-chat).

<a id="what-you-need"></a>

## Hardware

| Hardware | Guida |
| --- | --- |
| **2 × NVIDIA GeForce RTX 4060 Ti da 16 GiB** · Linux · CUDA | [Installazione](../INSTALL.md) |
| **AMD Ryzen Threadripper 1920X** · 128 GiB di RAM · NVMe da 512 GB · 12 worker CPU su 2 nodi NUMA | [Ottimizzazioni](OPTMIZATION.it.md) · [Risultati](LEZIONI.it.md) |
| **1 × Intel Xeon E5-2680 v4** · 128 GB DDR4-2133 · stesse due schede · 14 worker CPU | [Configurazione](../XEON_E5_2680_V4.md) · in programma, senza misure |

Tutte le frequenze sono quelle di fabbrica.

## Strumenti

Usa **OpenCode** o un altro client compatibile con le API OpenAI su `http://127.0.0.1:8080/v1`. Il Terminale elenca un solo modello, `deepseek-v4.1-flash-1214-abliterated-mix-128g`. [Collega il tuo client](../INSTALL.md#connect-a-coding-tool).

## Guida

[Tutte le guide](../) · [Risoluzione dei problemi](../INSTALL.md#troubleshooting) · [Segnala un problema](https://github.com/TomP321/Strata/issues) · [Come funziona](../DEEPSEEK41.md) · [Compiti di programmazione e tempi](LEZIONI.it.md) · [Esegui i test Python](../../benchmarks/README.md)

## Sostieni Strata

[Strata](https://github.com/Niko1221/Strata) è gratuito e open source. Puoi sostenere il progetto originale su [GitHub Sponsors](https://github.com/sponsors/Niko1221) o [Buy Me a Coffee](https://buymeacoffee.com/strataengine).

[Crediti](../../NOTICE.md) · [Licenza MIT](../../LICENSE)
