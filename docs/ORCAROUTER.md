# DeepSeek-V4.1-Flash-1214 Abliterated

[Italiano](lang/ORCAROUTER.it.md) · [Model card](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF)

Strata runs one Mix-128G backbone with [selected Mix-256G experts](EXPERTS.md) and the two
original DeepSeek Engram tables. See the [machine we used](hardware/README.md).
OrcaRouter edited the checkpoint to reduce refusals. Answers still
depend on the prompt, the template and the weights.

## Which files to keep

[Request access](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF)
and follow the [installation guide](INSTALL.md#put-the-files-together). The [file list](../terminal/recipe/weights.json)
pins the download revision, length and SHA-256 of every file. The nine files take **333,841,280,392 bytes**
(310.91 GiB) on disk.

| Files | Contents | Size |
| --- | --- | ---: |
| Parts 1, 3, 4 and 5 | Tokenizer, chat template and main weights | 106.148 GiB |
| Selected Mix-256G matrices | 40 shared experts and 392 routed experts | 6.811 GiB |
| [DeepSeek layers 1 and 14](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Original MXFP8 Engram tables | 189.127 GiB |
| OrcaRouter BF16 projector | Vision | 0.905 GiB |
| [ISTA-DASLab DSpark](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF#speculative-decoding) | MXFP4 draft predictor | 7.922 GiB |

Keep the four main parts and the BF16 projector together. The original two Engram files go in
`engram-1214-mxfp8/`. Strata reads only the requested rows and their E8M0 scales. The GGUF gate
and key/value projections still come from OrcaRouter.

Use the BF16 projector from the [abliterated checkpoint](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF).
OrcaRouter changed the image entry point and the image markers. The GGUF has 32 vision blocks
and keeps the projector weights in BF16 and the biases in F32.

Leave the [DSpark file](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF#speculative-decoding)
in `dspark/`. It holds the three draft blocks of DeepSeek 1214. Each block runs one shared expert
and three of its own 128 routed experts. The routed weights keep the original MXFP4 format.
The shared matrices use BF16. The Mix-256G file changes only the 40 main layers. Strata checks
each proposal with the main model. The server lists one model.

To check the files from the checkout, set `weights` to the folder containing part 1. This reads all nine files once.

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
The first table covers the 14,968 routed experts that keep their Mix-128G weights. We read the types
from the GGUF headers. Layer numbers start at zero.

| Routed gate and up | Routed down | Layers | Count |
| --- | --- | --- | ---: |
| IQ1_S | IQ1_S | 0–7, 9–18, 20, 22–24, 27, 29, 32, 34–36, 38–39 | 30 |
| IQ1_M | IQ1_S | 8, 21, 31 | 3 |
| IQ1_S | IQ1_M | 19, 26, 30, 37 | 4 |
| IQ1_S | IQ2_XXS | 25, 33 | 2 |
| IQ1_M | IQ2_XXS | 28 | 1 |

The [selected IDs](../terminal/recipe/layers.csv) use the following Mix-256G weights.
The [range list](../terminal/recipe/experts-256g.csv) records a file part, offset, length, type and SHA-256
for each matrix. It takes 1,296 reads to collect the gate, up and down matrices for 432 experts.

| Selected gate and up | Selected down | Experts |
| --- | --- | ---: |
| IQ3_XXS | IQ3_XXS | 97 |
| MXFP4 | MXFP4 | 121 |
| IQ3_XXS | MXFP4 | 51 |
| IQ3_XXS | IQ3_S | 46 |
| IQ2_S | IQ3_XXS | 45 |
| IQ3_XXS | IQ2_S | 16 |
| IQ3_S | MXFP4 | 8 |
| MXFP4 | IQ3_S | 8 |

All 40 shared experts use Q6_K for gate and down and Q8_0 for up. The router is F32.
Token embeddings use Q4_K and the output head uses Q6_K.

CUDA 0 takes layers 0–19, the three draft blocks and vision. CUDA 1 takes layers 20–39 and the output head.
The [expert profile](../terminal/recipe/expert-scores.json) helps choose which weights to keep on each card.
The router still decides which experts run. See the [layer list](../terminal/recipe/layers.csv)
and the [optimizations](optimizations/README.md).
