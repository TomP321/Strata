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

**One model, on two 16 GiB graphics cards.** Chat with DeepSeek-V4.1-Flash-1214 Abliterated or use it with your favorite coding tools. The Terminal in this independent build of [Strata](https://github.com/Niko1221/Strata) runs OrcaRouter's Mix-128G build with MTP drafting and reads pictures on the first card. It needs no cloud service.

## Models

<details>
<summary><img src="docs/media/models/deepseek.svg" width="22" alt="" align="middle"> &nbsp;<b>DeepSeek-V4.1-Flash-1214 Abliterated</b> · OrcaRouter Mix-128G</summary>

| Provider | Files | Size |
| --- | --- | ---: |
| **OrcaRouter · Mix-128G** | 5 GGUF files · 1 BF16 projector | 210.05 GiB |
| **ISTA-DASLab · DSpark** | MXFP4 · 1 draft predictor | 7.92 GiB |

**217.98 GiB on disk** for all seven files, 234,049,771,552 bytes in all. One session, up to 1,048,576 tokens of context
and 393,216 tokens for reasoning and the answer together, within the space left by the prompt. Reasoning starts at **Max**.
MTP drafting is on.

The second GGUF file holds the IQ4_NL Engram table. Strata reads its rows for layers 1 and 14 from the NVMe drive
on demand. Pictures go through OrcaRouter's matched BF16 projector on the first card. The original DeepSeek-V4.1-Flash-1214
checkpoint is upstream only. Its Engram safetensors and vision projector are never loaded, and no separate `--engram` file is used.

DSpark is a *draft predictor* that ISTA-DASLab publishes separately. Its three extra blocks run on the first card
and each one selects 3 of its 128 experts. The main OrcaRouter model verifies its proposals. The server lists one model.

The 40 layers are split 20 and 20 across the two cards. Each layer picks 6 of its 384 routed experts per token and
runs one shared expert. The routed experts average 1.59 bits per weight. Their gate and up matrices use IQ1_S in 36 layers
and IQ1_M in layers 8, 21, 28 and 31. Their down matrices use IQ1_S in 33 layers, IQ1_M in layers 19, 26, 30 and 37
and IQ2_XXS in layers 25, 28 and 33. The shared experts use Q5_K and the router is F32. Layer numbers start at zero.

A read-only expert profile for Italian, Python, Django, FastAPI, Blender and meshes in STL, OBJ and glTF controls placement only.

[Model card](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF) · [DSpark draft predictor](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF#speculative-decoding) · [Upstream DeepSeek model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [How the model is set up](docs/DEEPSEEK41.md) · [Mix-128G guide](docs/ORCAROUTER.md) · [File checksums](docs/orcarouter-mix-128g.sha256)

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
Keep the projector alongside them and the draft predictor in `dspark/`.

```sh
export STRATA_MODEL_DIR=/path/to/models/deepseek41-orcarouter
```

**First download?** [Request access](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF) to OrcaRouter's files on Hugging Face, then run this once.
It uses `models/deepseek41-orcarouter/` in the checkout unless you set the folder above.

```bash
read -rsp "Hugging Face read token " HF_TOKEN && echo
HF_TOKEN="$HF_TOKEN" terminal/.venv/bin/python terminal/tools/strata_weights.py --download
unset HF_TOKEN
```

**Coming from an earlier release?** Leave your older files where they are. This release reads the new folder only.
The [upgrade notes](docs/INSTALL.md#upgrade-from-an-earlier-release) cover the rest.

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
| **AMD Ryzen Threadripper 1920X** · 128 GiB RAM · 512 GB NVMe · 12 CPU workers on 2 NUMA nodes | [How we tuned it](OPTMIZATION.md) · [What we measured](docs/LESSONS.md) |
| **1 × Intel Xeon E5-2680 v4** · 128 GB DDR4-2133 · same two cards · 14 CPU workers | [How to set it up](docs/XEON_E5_2680_V4.md) · planned, unmeasured |

Everything runs at stock clocks.

## Tools

Use **OpenCode** or another OpenAI-compatible client with `http://127.0.0.1:8080/v1`.
The Terminal lists one model, `deepseek-v4.1-flash-1214-abliterated-mix-128g`. [Connect a coding tool](docs/INSTALL.md#connect-a-coding-tool).

## Help

[All guides](docs) · [Troubleshooting](docs/INSTALL.md#troubleshooting) · [Report a bug](https://github.com/TomP321/Strata/issues) ·
[How it works](docs/DEEPSEEK41.md) · [Coding tasks and timings](docs/LESSONS.md) · [Run the Python tests](benchmarks/README.md)

## Support Strata

[Strata](https://github.com/Niko1221/Strata) is free and open source. You can support the original project on
[GitHub Sponsors](https://github.com/sponsors/Niko1221) or [Buy Me a Coffee](https://buymeacoffee.com/strataengine).

[Credits](NOTICE.md) · [MIT license](LICENSE)
