# DeepSeek-V4.1-Flash-1214 Abliterated

Run `terminal/strata serve` to start **OrcaRouter Mix-128G with selected Mix-256G experts**. The Terminal reads the same
[run config](../terminal/recipe/deepseek-1214.json) on each start. The server listens on
`127.0.0.1:8080` and takes one request at a time.

## What to download

[Allow access on Hugging Face](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF)
and follow the [installation instructions](INSTALL.md). The [manifest](../terminal/recipe/weights.json)
pins the source revision, size and SHA-256 of every file. The nine files occupy **310.02 GiB**.

| Files | Use | Size |
| --- | --- | ---: |
| OrcaRouter Mix-128G parts 1, 3, 4 and 5 | Base weights, tokenizer and chat template | 106.15 GiB |
| Selected Mix-256G experts | 40 shared and 341 routed | 5.92 GiB |
| DeepSeek MXFP8 tables | Engram weights and scales | 189.13 GiB |
| OrcaRouter BF16 projector | Pictures | 0.91 GiB |
| ISTA-DASLab DSpark MXFP4 | Draft tokens for the same model | 7.92 GiB |

Use the projector and template for the abliterated checkpoint. The engine reads the Engram rows for
layers 1 and 14 from the two original SafeTensors files on NVMe. [File names and layer types](ORCAROUTER.md).

## What runs on each card

| Device | Work |
| --- | --- |
| CUDA 0 | Layers 0–19, the vision tower and the three DSpark blocks |
| CUDA 1 | Layers 20–39 and the Q6_K output head |
| CPU | Experts outside the GPU cache, Engram reads and prompt staging |

The cards split the model at layer 20. The draft blocks have indices 40–42 in the engine. A range
ending at 42 in the first CUDA log line includes those blocks. The Terminal reports the two
non-overlapping ranges of the 40 main layers.

## Which experts run

Each layer has 384 routed experts. The F32 router selects **six per token**. A shared expert also
runs. Its gate and down projections use Q6_K and its up projection uses Q8_0. The [expert map](EXPERTS.md)
lists the 341 selected IDs and all three formats by layer. The AVX2 path batches activations that need
the same IQ1_S rows. Other types use their own dot products.

DSpark proposes up to five tokens per step. Each draft block uses three of its 128 experts.
OrcaRouter verifies the candidates. The cumulative confidence threshold of 0.50 limits how much
work to spend on a speculative window.

## Which experts stay in memory

Strata keeps 165 routed experts from Mix-256G on CUDA 0 and 176 on CUDA 1.
The [profile](../terminal/recipe/expert-scores.json) orders the remaining experts for placement on the cards.
The Terminal writes 43 rows of 384 little-endian 32-bit scores. In each of the last three rows
only the first 128 entries belong to experts. The rest are zero. The Terminal checks the 66,048
bytes against the digest in the run config. The engine reads the profile without updating it.

The profile comes from Italian prompts covering Python, Django, FastAPI, Blender and meshes.
It affects placement. The model still selects its experts on every token. Up to 28 recent experts
per main layer can occupy the changing part of the cache. Counts depend on free VRAM at startup.

## Context and answers

The context is 1,048,576 tokens. At most 393,216 tokens go to reasoning and the answer together, and a long
prompt leaves less room. The prefill chunk of 8,192 is the number of prompt tokens processed together.
It places no 8,192-token limit on an answer.

Reasoning defaults to `max`, temperature to 1.0 and top-p to 1.0. MTP is on through DSpark.
The picture tower stays on CUDA 0. For a compatible text prompt the engine can keep a checkpoint near
the first user turn and another near the end. When a turn adds too few tokens for a checkpoint inside the
read, Strata can keep the state just before the turn. This lets a client
[resume after an interruption](LESSONS.md#resuming-an-interrupted-turn) even if it changes the end of a tool
result. In a single session with pictures, Strata keeps the start of the turn and, when the read allows it,
a point near the end of the prompt after the last picture. A point is usable only if the tokens up to it
match and the same pictures occur at the same positions. A server restart clears these points.

[Install](INSTALL.md) · [Prefill, decode and reuse](LESSONS.md) · [Moving to the Xeon](XEON_E5_2680_V4.md)
