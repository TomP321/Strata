# DeepSeek-V4.1-Flash-1214 Abliterated

[Italiano](lang/ORCAROUTER.it.md) · [Model card](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF)

OrcaRouter publishes two GGUF builds of a checkpoint edited to refuse fewer requests. We chose **Mix-128G**
for a Threadripper 1920X with 128 GiB of RAM, a 512 GB NVMe drive and two 16 GiB RTX 4060 Ti cards.
The weights outside Engram take 114.0 GB. Mix-256G needs 235.8 GB for the same parts.

**Before you download**, the [Terminal in this checkout](../terminal/strata.py) checks the GSQ-RCO
files and tokenizer. Changing `STRATA_MODEL_DIR` alone cannot switch it to Mix-128G. This page describes
the separate local build used for the tests below.

## Which files to keep

[Request access on Hugging Face](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF)
and use the [revision we checked](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF/tree/5eb4c98642af002456366f559d3b27419d2cc53b).
The six files total **225,543,491,520 bytes** (210.05 GiB), including vision.

| Files | Contents | Size |
| --- | --- | ---: |
| `Mix-128G/` parts 1, 3, 4 and 5 | Tokenizer, chat template and main weights | 106.148 GiB |
| `Mix-128G/` part 2 | IQ4_NL Engram table for layers 1 and 14 | 103.000 GiB |
| `mmproj-DeepSeek-V4.1-Flash-1214-abliterated-BF16.gguf` | Vision projector | 0.905 GiB |

Keep all five parts together. The engine reads the Engram rows it needs from part 2 on the NVMe drive.
There is no separate safetensors download. Use OrcaRouter's projector and the chat template from part 1.
The image input changed with the checkpoint. The importance matrix is for quantization. DSpark is absent.

To check the files from the checkout, set `weights` to the folder containing `Mix-128G/` and the projector.
This reads all six files once.

```sh
weights=/path/to/orcarouter
(cd "$weights" && sha256sum --check -) < docs/orcarouter-mix-128g.sha256
```

## Server settings

The local server lists one model, `deepseek-v4.1-flash-1214-abliterated-mix-128g`.
[Check the model ID](INSTALL.md#connect-a-coding-tool) before connecting a client.
One session has 1,048,576 tokens of context. Reasoning starts at **Max**. Reasoning and the answer
share up to 393,216 tokens within the space left by the prompt. Prefill runs in chunks of 8,192
tokens. Drafting is off.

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

## What we checked on two cards

CUDA 0 takes layers 0–19 and the vision tower. CUDA 1 takes layers 20–39 and the output head.
During decode the other card can compute a quarter of the rows of three attention projections in each layer.
The local build accepts Q4_K for `attn_q_b` and `attn_output_b`, and Q5_K for `attn_output_a`.
The [row split in this checkout](../engine/src/dsv41/ds4_model.cu) accepts Q5_K only.

We ran the 120 projections with the downloaded weights and synthetic inputs, once with each card taking
the first three quarters of the rows. All 3,686,400 output values matched the corresponding single-card
calculations bit for bit. This checks how the work is split. Generation speed and answer quality
need separate tests.

[How we split the rows and checked the result](../OPTMIZATION.md#sharing-the-attention-projections)

## How much changes with quantization

[OrcaRouter's measurements](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF)
compare both builds with the unquantized abliterated checkpoint on 32 windows of 2,048 tokens from WikiText-2.

| Build | Bits per routed weight | Same most likely next token | Perplexity increase |
| --- | ---: | ---: | ---: |
| Mix-128G | 1.59 | 79.58% | 44.4% |
| Mix-256G | 3.36 | 93.17% | 3.8% |

OrcaRouter reports that long reasoning and math are particularly sensitive to the smaller build.
For Python, check the generated programs against tests. The [OpenCode timings](LESSONS.md) in this
repository were measured with GSQ-RCO IQ2_XXS.
