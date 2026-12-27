<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Run DeepSeek V4.1 Flash on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="#install"><img src="https://img.shields.io/badge/Linux-CUDA-0ab887" alt="Linux, CUDA"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/TomP321/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Buy Strata a coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.it.md">Italiano</a></sub></p>

**One model, on two 16 GiB graphics cards.** Chat with DeepSeek-V4.1-Flash-1214 or use it with your favorite coding tools. The Terminal in this independent build of [Strata](https://github.com/Niko1221/Strata) uses the original Engram tables and reads pictures on the first card.

## Models

<details>
<summary><img src="docs/media/models/deepseek.svg" width="22" alt="" align="middle"> &nbsp;<b>DeepSeek-V4.1-Flash-1214</b> · GSQ-RCO IQ2_XXS</summary>

| Provider | Files | Size |
| --- | --- | ---: |
| **ISTA-DASLab · GSQ-RCO** | IQ2_XXS · 5 GGUF files | 129.27 GiB |
| **DeepSeek · Engram** | Original MXFP8 · 2 safetensors files | 189.13 GiB |
| **ISTA-DASLab · Vision** | BF16 · 1 projector | 0.91 GiB |

**319.30 GiB on disk** for all eight files. One session, up to 1,048,576 tokens of context and 393,216 tokens
for reasoning and the answer together, within the space left by the prompt. Reasoning starts at **Max**. Drafting is off.

[Model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) · [How the model is set up](docs/DEEPSEEK41.md) · [All 40 layers](terminal/recipe/layers.csv)

</details>

<details>
<summary><img src="docs/media/models/deepseek.svg" width="22" alt="" align="middle"> &nbsp;<b>DeepSeek-V4.1-Flash-1214 Abliterated</b> · OrcaRouter Mix-128G · local build</summary>

The Terminal in this checkout runs GSQ-RCO only. We used a separate local build for Mix-128G.

**Mix-128G** takes **210.05 GiB** for five GGUF files and its BF16 projector. The second file holds
the IQ4_NL Engram table. The routed experts average 1.59 bits per weight. The shared experts use Q5_K.

The [Mix-128G guide](docs/ORCAROUTER.md) covers the files, all 40 layers and the two-card CUDA checks.

[Model card](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF) · [File checksums](docs/orcarouter-mix-128g.sha256)

</details>

## Install

### Terminal app

On **Linux x86-64** with two RTX 4060 Ti cards, install the [build tools](docs/INSTALL.md#what-you-need) first.
Setup builds the engine and installs the Terminal. The model is a separate download.

<details open>
<summary><b>Install commands</b></summary>

```sh
git clone https://github.com/TomP321/Strata.git
cd Strata
./setup.sh
```

**Already have the files?** Point Strata at the folder that holds the five GGUF files.
Keep the projector alongside them and the two Engram files in `engram/`.

```sh
export STRATA_MODEL_DIR=/path/to/models/deepseek41
```

**First download?** Run this once. It uses `models/deepseek41/` in the checkout unless you set the folder above.

```sh
terminal/.venv/bin/python terminal/tools/strata_weights.py --download
```

**Start the server.** Leave this terminal open.

```sh
terminal/strata check
terminal/strata serve
```

</details>

Open [the chat](http://127.0.0.1:8080/) or run **`terminal/strata-chat`** in another terminal.
To start the server on demand with just **`strata-chat`**, see [Starting from the terminal](docs/INSTALL.md#start-with-strata-chat).

<a id="what-you-need"></a>

## Hardware

| Hardware | Guide |
| --- | --- |
| **2 × NVIDIA GeForce RTX 4060 Ti 16 GiB** · Linux · CUDA | [Install](docs/INSTALL.md) |
| **AMD Ryzen Threadripper 1920X** · 128 GiB RAM · 512 GB NVMe | [How we tuned it](OPTMIZATION.md) · [What we measured](docs/LESSONS.md) |
| **1 × Intel Xeon E5-2680 v4** · 128 GB DDR4-2133 · same two cards | [How to set it up](docs/XEON_E5_2680_V4.md) · untested |

## Tools

Use **OpenCode** or another OpenAI-compatible client with `http://127.0.0.1:8080/v1`.
The Terminal lists one model, `deepseek-v4.1-flash-gsq-rco-iq2_xxs`. [Connect a coding tool](docs/INSTALL.md#connect-a-coding-tool).

## Help

[All guides](docs) · [Troubleshooting](docs/INSTALL.md#troubleshooting) · [Report a bug](https://github.com/TomP321/Strata/issues) ·
[How it works](docs/DEEPSEEK41.md) · [Coding tasks and timings](docs/LESSONS.md)

## Support Strata

[Strata](https://github.com/Niko1221/Strata) is free and open source. You can support the original project on
[GitHub Sponsors](https://github.com/sponsors/Niko1221) or [Buy Me a Coffee](https://buymeacoffee.com/strataengine).

[Credits](NOTICE.md) · [MIT license](LICENSE)
