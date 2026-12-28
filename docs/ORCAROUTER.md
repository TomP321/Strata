# DeepSeek-V4.1-Flash-1214 Abliterated

[Italiano](lang/ORCAROUTER.it.md) · [Model card](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF)

This build of Strata runs **Mix-128G** with one Threadripper 1920X, 128 GiB of RAM, a 512 GB NVMe drive
and two 16 GiB RTX 4060 Ti cards. OrcaRouter edited the checkpoint to reduce refusals. Answers still
depend on the prompt, the template and the weights.

## Which files to keep

[Request access](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF)
and follow the [installation guide](INSTALL.md#put-the-files-together). The [file list](../terminal/recipe/weights.json)
pins the download revision, length and SHA-256 of every file. The seven files take **234,049,771,552 bytes**
(217.98 GiB) on disk.

| Files | Contents | Size |
| --- | --- | ---: |
| Parts 1, 3, 4 and 5 | Tokenizer, chat template and main weights | 106.148 GiB |
| Part 2 | IQ4_NL Engram table for layers 1 and 14 | 103.000 GiB |
| OrcaRouter BF16 projector | Vision | 0.905 GiB |
| [ISTA-DASLab DSpark](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF#speculative-decoding) | MXFP4 draft predictor | 7.922 GiB |

Put all five parts and the projector in the same folder. The engine reads the Engram rows it needs
from part 2 on NVMe. Keep just the draft file under `dspark/` in that folder. Strata uses it to propose
tokens and checks them with Mix-128G. Only the main model appears in the model list.

To check the files from the checkout, set `weights` to the folder containing part 1. This reads all seven files once.

```sh
weights=/path/to/deepseek41-orcarouter
(cd "$weights" && sha256sum --check -) < docs/orcarouter-mix-128g.sha256
```

## Server settings

[Connect a client](INSTALL.md#connect-a-coding-tool) to `deepseek-v4.1-flash-1214-abliterated-mix-128g`.
One session has 1,048,576 tokens of context. Reasoning starts at **Max**. Reasoning and the answer
share up to 393,216 tokens within the space left by the prompt. Prefill runs in chunks of 8,192 tokens.

## Which experts run

Each of the 40 layers has 384 routed experts. The router selects six per token. One shared expert also runs.
We read the types from the GGUF headers. Layer numbers start at zero.

| Routed gate and up | Routed down | Layers | Count |
| --- | --- | --- | ---: |
| IQ1_S | IQ1_S | 0–7, 9–18, 20, 22–24, 27, 29, 32, 34–36, 38–39 | 30 |
| IQ1_M | IQ1_S | 8, 21, 31 | 3 |
| IQ1_S | IQ1_M | 19, 26, 30, 37 | 4 |
| IQ1_S | IQ2_XXS | 25, 33 | 2 |
| IQ1_M | IQ2_XXS | 28 | 1 |

Across the 120 routed matrices, 105 use IQ1_S, 12 use IQ1_M and three use IQ2_XXS. The router is F32.
All three shared expert matrices use Q5_K in every layer. Token embeddings use Q4_K and the output head uses Q6_K.

CUDA 0 takes layers 0–19, the three draft blocks and vision. CUDA 1 takes layers 20–39 and the output head.
The [expert profile](../terminal/recipe/expert-scores.json) helps choose which weights to keep on each card.
The router still decides which experts run. See the [layer list](../terminal/recipe/layers.csv)
and the [measurements](../OPTMIZATION.md).

## How much changes with quantization

[OrcaRouter](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF#pick-a-build)
compared Mix-128G with a lossless conversion of the same edited checkpoint on 32 windows of 2,048 tokens
from WikiText-2. The most likely next token agreed **79.58%** of the time. Perplexity rose **44.4%**.
Those measurements cover text prediction on that sample. For Python, see the [ten OpenCode tasks](LESSONS.md)
and [the checks we ran](../benchmarks/README.md).
