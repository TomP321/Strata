<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Run DeepSeek V4.1 Flash on your own computer.</h3>
<p align="center">Python backends, cybersecurity and AI model development.</p>

<p align="center">
  <a href="#model">Model</a> · <a href="#expert-map">Expert map</a> · <a href="#install"><b>Install</b></a> ·
  <a href="docs/hardware/README.md">Hardware</a> · <a href="docs/optimizations/README.md">Optimizations</a> ·
  <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="#install"><img src="https://img.shields.io/badge/Linux-CUDA-0ab887" alt="Linux, CUDA"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/TomP321/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Buy Strata a coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.it.md">Italiano</a></sub></p>

**The goal is to lose as little quality as possible to quantization** when you build Python backends,
review a system for security issues or train an AI model. The work we had in mind includes Django and FastAPI,
threat analysis and defense, and pre-training, post-training and fine-tuning with PyTorch and TensorFlow.

This independent build of [Strata](https://github.com/Niko1221/Strata) runs one model locally,
**DeepSeek-V4.1-Flash-1214 Abliterated**. It uses OrcaRouter Mix-128G, takes selected experts from Mix-256G
and reads the original DeepSeek Engram tables. The [expert map](#expert-map) shows exactly which weights changed.

## Model

<details>
<summary><img src="docs/media/models/deepseek.svg" width="22" alt="" align="middle"> &nbsp;<b>DeepSeek-V4.1-Flash-1214 Abliterated</b> · Files and settings</summary>

| Provider | Files | Size |
| --- | --- | ---: |
| **OrcaRouter · Mix-128G** | Parts 1, 3, 4 and 5 · BF16 projector | 107.05 GiB |
| **OrcaRouter · Mix-256G** | 40 shared experts and 398 routed experts | 6.89 GiB |
| **DeepSeek · Engram** | Two original MXFP8 tables | 189.13 GiB |
| **ISTA-DASLab · DSpark** | MXFP4 · 1 draft predictor | 7.92 GiB |

**310.99 GiB on disk** for all nine files, 333,920,631,368 bytes in all. One session, up to 1,048,576 tokens of context
and 393,216 tokens for reasoning and the answer together, within the space left by the prompt. Reasoning starts at **Max**.
MTP drafting is on.

The Terminal reads the original [DeepSeek Engram tables](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
from the NVMe drive as layers 1 and 14 need them. The BF16 vision projector comes from the same
Abliterated checkpoint as the main model. Pictures run on the first card.

DSpark is a *draft predictor* that ISTA-DASLab publishes separately. Its three extra blocks run on the first card
and each one selects 3 of its 128 experts. The main OrcaRouter model verifies its proposals. The server lists one model.

In each layer the F32 router picks six of 384 experts per token. One shared expert also runs.
The [model guide](docs/ORCAROUTER.md) lists the weight formats. The [hardware guide](docs/hardware/README.md)
shows where the weights, images and draft tokens go.

[Model card](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF) · [DSpark draft predictor](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF#speculative-decoding) · [Upstream DeepSeek model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [How the model is set up](docs/DEEPSEEK41.md) · [File checksums](docs/orcarouter-mix-128g.sha256)

</details>

## Expert map

**398 routed experts and all 40 shared experts** use the gate, up and down matrices from Mix-256G.
The other 14,962 routed experts keep the Mix-128G weights. Blue diamonds mark 11 IDs selected from AI
model development samples. Purple dots mark 10 from cybersecurity. Brown squares mark 51 from Python
code reviews. These 51 use MXFP4 for all three matrices. Red triangles mark six IDs used often in
both code reviews and in two requests to write a Transformer. All four groups count toward the 398.

[![Expert map by layer and GPU. Green marks show Mix-256G weights. S marks the shared expert.](docs/media/expert-map.svg)](docs/EXPERTS.md)

[All IDs and formats](docs/EXPERTS.md) · [Download the offline viewer](docs/experts.html) · [How we chose the experts](docs/optimizations/README.md#choosing-the-experts)

## Install

### Terminal app

Check the [hardware](docs/hardware/README.md) and install the [build tools](docs/INSTALL.md#what-you-need) first.
Setup builds the engine and installs the Terminal. The model is a separate download.

<details open>
<summary><b>Install commands</b></summary>

```sh
git clone https://github.com/TomP321/Strata.git
cd Strata
./setup.sh
```

**Already have the files?** Point Strata at the [folder with the nine files](docs/INSTALL.md#put-the-files-together).
The downloader can reuse an existing Mix-128G directory and fetch just the missing files.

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

**Start the server.** Leave this terminal open.

```sh
terminal/strata check
terminal/strata serve
```

</details>

Open [the chat](http://127.0.0.1:8080/) or run **`terminal/strata-chat`** in another terminal.
To start the server on demand with just **`strata-chat`**, see [Starting from the terminal](docs/INSTALL.md#start-with-strata-chat).

**Two machines, one conversation.** `terminal/strata serve` uses both cards in this machine.
With the same installation on a second machine, run `terminal/strata combined --first-stage user@first`
on the one serving the chat. [Set up combined inference](docs/INSTALL.md#run-one-session-on-two-machines),
[start it at boot](docs/INSTALL.md#keep-the-combined-server-running)
or read [how the four cards share the work](docs/optimizations/README.md#one-session-on-four-cards).

## Tools

Use **OpenCode** or another OpenAI-compatible client with `http://127.0.0.1:8080/v1`.
The Terminal lists one model, `deepseek-v4.1-flash-1214-abliterated-mix-128g`. [Connect a coding tool](docs/INSTALL.md#connect-a-coding-tool).

## Help

[Updating an installation](docs/INSTALL.md#upgrade-from-an-earlier-release) · [Troubleshooting](docs/INSTALL.md#troubleshooting) · [Report a bug](https://github.com/TomP321/Strata/issues) ·
[How it works](docs/DEEPSEEK41.md) · [Prefill, decode and reuse](docs/LESSONS.md)

## Support Strata

[Strata](https://github.com/Niko1221/Strata) is free and open source. You can support the original project on
[GitHub Sponsors](https://github.com/sponsors/Niko1221) or [Buy Me a Coffee](https://buymeacoffee.com/strataengine).

[Credits](NOTICE.md) · [MIT license](LICENSE)
