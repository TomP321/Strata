# DeepSeek-V4.1-Flash-1214

Run `terminal/strata serve` to start this model. The same [run config](../terminal/recipe/deepseek-1214.json)
is used every time. The server listens on `127.0.0.1:8080` and takes one request at a time.

This page describes GSQ-RCO IQ2_XXS. For the other set of weights, see
[OrcaRouter's DeepSeek-V4.1-Flash-1214 Abliterated](ORCAROUTER.md).

## What to download

[The file list](../terminal/recipe/weights.json) pins the five GSQ-RCO IQ2_XXS shards and the BF16 projector
from [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)
and two original MXFP8 Engram files from [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).
Strata reads the tokenizer and the chat template from the first GGUF and checks
[all five digests](../terminal/recipe/tokenizer-hashes.json). [Where the files go](INSTALL.md#put-the-files-together).

## What runs on each card

| | CUDA 0 | CUDA 1 |
| --- | --- | --- |
| Layers, numbered from zero | 0–19 | 20–39 |
| Also on this card | BF16 vision tower | Output head |
| Fixed routed experts at startup on the test machine | 715 | 734 |
| Host staging buffers / device slots for prefill | 32 / 16 | 32 / 16 |

The two cards take turns running their layers. During decode, the card that owns a layer can ask the other
one to compute a quarter of the rows of three Q5_K projections. Each card computes whole rows. Strata checks
the split against the original calculation the first time through. [What we measured](LESSONS.md).

## Which experts run

Each of the 40 layers has 384 routed experts. The router selects **six per token**. The shared expert also runs.
The router uses BF16 and the shared expert uses Q5_K for gate, up and down. Engram runs at layers 1 and 14.

IQ2_XXS names the GGUF set. The three routed matrices can have different types within one layer.
For example, layer 6 uses IQ1_M for gate and up, and IQ2_XXS for down. Here is the count across all 40 layers.
[See each layer](../terminal/recipe/layers.csv).

| Routed gate and up | Routed down | Layers |
| --- | --- | ---: |
| IQ1_M | IQ1_M | 10 |
| IQ1_M | IQ2_XXS | 13 |
| IQ1_M | IQ2_XS | 3 |
| IQ2_XXS | IQ2_XXS | 3 |
| IQ2_XXS | IQ2_XS | 5 |
| IQ2_XS | IQ1_M | 1 |
| IQ2_XS | IQ2_XXS | 1 |
| IQ2_XS | IQ2_XS | 4 |

## Which experts stay in memory

The [expert profile](../terminal/recipe/expert-scores.json) has one score per expert in layer order.
The Terminal writes the 15,360 scores as little-endian 32-bit integers and checks the 61,440-byte file
against the digest in the run config. The engine reads the profile without updating it. The scores choose
which experts get the first places in VRAM. The model's router still makes the choice for each token.

On the Threadripper, 1,449 experts had fixed places in VRAM. Of the 13,911 left, **12,934 were copied into
RAM** in two NUMA groups, using about 111.4 GB. The remaining 977 were read in place from the files.
`--mmap-experts off` asks Strata to copy what fits. The operating system can cache file reads in spare RAM.
Up to 28 recent experts per layer can occupy the changing part of the VRAM cache. A recent copy and its
host copy count as one expert. Available memory at startup changes these counts.

## Context and answers

The context is 1,048,576 tokens. At most 393,216 tokens go to reasoning and the answer together, and a long
prompt leaves less room. The prefill chunk of 8,192 is the number of prompt tokens processed together.
It places no 8,192-token limit on an answer.

Reasoning defaults to `max`, temperature to 1.0 and top-p to 1.0. DSpark and MTP are off.
The picture tower stays on CUDA 0. For a compatible text prompt the engine can keep a checkpoint near
the first user turn and another near the end. When a turn adds too few tokens for a checkpoint inside the
read, Strata can keep the state just before the turn. This lets a client
[resume after an interruption](LESSONS.md#resuming-an-interrupted-turn) even if it changes the end of a tool
result. In a single session with pictures, Strata keeps the start of the turn and, when the read allows it,
a point near the end of the prompt after the last picture. A point is usable only if the tokens up to it
match and the same pictures occur at the same positions. A server restart clears these points.

[Install](INSTALL.md) · [Coding tasks and timings](LESSONS.md) · [Moving to the Xeon](XEON_E5_2680_V4.md)
