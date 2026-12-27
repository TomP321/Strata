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

**Un modello su due schede da 16 GiB.** Usa DeepSeek-V4.1-Flash-1214 in chat o con i tuoi strumenti di programmazione. Il Terminale di questa versione indipendente di [Strata](https://github.com/Niko1221/Strata) usa gli Engram originali e legge le immagini sulla prima GPU.

## Modelli

<details>
<summary><img src="../media/models/deepseek.svg" width="22" alt="" align="middle"> &nbsp;<b>DeepSeek-V4.1-Flash-1214</b> · GSQ-RCO IQ2_XXS</summary>

| Fornitore | File | Spazio |
| --- | --- | ---: |
| **ISTA-DASLab · GSQ-RCO** | IQ2_XXS · 5 GGUF | 129,27 GiB |
| **DeepSeek · Engram** | MXFP8 originali · 2 file safetensors | 189,13 GiB |
| **ISTA-DASLab · Visione** | BF16 · 1 proiettore | 0,91 GiB |

**319,30 GiB su disco** per gli otto file. Una sessione, fino a 1.048.576 token di contesto e 393.216 token fra ragionamento e risposta, entro lo spazio lasciato dal prompt. Ragionamento **Max**, MTP spento.

[Scheda del modello](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [GGUF GSQ-RCO](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) · [La ricetta](../../terminal/recipe/deepseek-1214.json) · [I 40 layer](../../terminal/recipe/layers.csv) · [File e impronte SHA-256](../../terminal/recipe/weights.json)

</details>

<details>
<summary><img src="../media/models/deepseek.svg" width="22" alt="" align="middle"> &nbsp;<b>DeepSeek-V4.1-Flash-1214 Abliterated</b> · OrcaRouter Mix-128G · build locale</summary>

Il Terminale di questo repository avvia solo GSQ-RCO. Per Mix-128G abbiamo usato una build locale separata.

**Mix-128G** occupa **210,05 GiB** per cinque file GGUF e il suo proiettore BF16. Il secondo file contiene la tabella Engram IQ4_NL. Gli esperti instradati usano in media 1,59 bit per peso. Gli esperti condivisi usano Q5_K.

La [guida a Mix-128G](ORCAROUTER.it.md) descrive i file, i 40 layer e le verifiche CUDA sulle due schede.

[Scheda del modello](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF) · [Impronte SHA-256](../orcarouter-mix-128g.sha256)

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

**Hai già i file?** Indica la cartella che contiene i cinque GGUF. Tieni il proiettore nella stessa cartella e i due file Engram in `engram/`.

```sh
export STRATA_MODEL_DIR=/percorso/dei/modelli/deepseek41
```

**Primo download?** Esegui il comando una volta. Se non hai indicato una cartella, i file andranno in `models/deepseek41/` nel repository.

```sh
terminal/.venv/bin/python terminal/tools/strata_weights.py --download
```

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
| **AMD Ryzen Threadripper 1920X** · 128 GiB di RAM · NVMe da 512 GB | [Ottimizzazioni](OPTMIZATION.it.md) · [Risultati](LEZIONI.it.md) |
| **1 × Intel Xeon E5-2680 v4** · 128 GB DDR4-2133 · stesse due schede | [Configurazione](../XEON_E5_2680_V4.md) · da provare |

## Strumenti

Usa **OpenCode** o un altro client compatibile con le API OpenAI su `http://127.0.0.1:8080/v1`. Il Terminale elenca un solo modello, `deepseek-v4.1-flash-gsq-rco-iq2_xxs`. [Collega il tuo client](../INSTALL.md#connect-a-coding-tool).

## Guida

[Tutte le guide](../) · [Risoluzione dei problemi](../INSTALL.md#troubleshooting) · [Segnala un problema](https://github.com/TomP321/Strata/issues) · [Come funziona](../DEEPSEEK41.md) · [Compiti di programmazione e tempi](LEZIONI.it.md)

## Sostieni Strata

[Strata](https://github.com/Niko1221/Strata) è gratuito e open source. Puoi sostenere il progetto originale su [GitHub Sponsors](https://github.com/sponsors/Niko1221) o [Buy Me a Coffee](https://buymeacoffee.com/strataengine).

[Crediti](../../NOTICE.md) · [Licenza MIT](../../LICENSE)
