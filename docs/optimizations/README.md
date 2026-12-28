# How we tuned DeepSeek-V4.1-Flash-1214 Abliterated

[Italiano](README.it.md) · [Hardware](../hardware/README.md) · [Install](../INSTALL.md) · [Run config](../../terminal/recipe/deepseek-1214.json) · [Expert map](../EXPERTS.md)

[Experts](#choosing-the-experts) · [Placement](#keeping-the-selected-weights-on-the-cards) · [Routing](#starting-cpu-work-earlier) · [DSpark](#verifying-proposed-tokens) · [Prefill](#reading-a-new-prompt) · [Attention](#writing-attention-indices-directly) · [Output head](#repacking-the-output-head) · [Resume](#resuming-a-coding-session) · [Checks](#checking-a-change)

The goal is to preserve as much quality as possible for Python backends, cybersecurity and AI model
development. Most of the model fits in the smaller Mix-128G formats. We spend more memory on the
experts used often in this work and on the two original Engram tables. The server runs one model in
one session. The [hardware guide](../hardware/README.md) gives the memory use after loading.

## Choosing the experts

An expert is a layer and an ID. We keep all 384 IDs in each layer. The F32 router chooses six of
them for every token. One shared expert also runs. Strata keeps the router and the order in which
the six results are combined.

For **all 40 shared experts** we took gate, up and down from Mix-256G. The three matrices went from
Q5_K to Q6_K, Q8_0 and Q6_K. We also took the three matrices for **398 routed experts** from the same
OrcaRouter revision. The other 14,962 routed experts keep the Mix-128G weights.

1. For the first 320 IDs we recorded router choices on Italian OpenCode prompts and code. The samples
   covered Django, FastAPI, TensorFlow, PyTorch, Python, access control, Italian and Blender. We left
   out the common prefix and reserved space on both cards.
2. We checked 224 more prompts through OpenCode at Max effort. There were 144 on model development,
   64 on security and 16 on general Python. We counted just the question and the first 128 positions
   of generation. We dropped the system prompt and rejected draft tokens. We gave the two phases
   equal weight and averaged the rates over the questions.
3. We split the questions into two series of 112. For each topic we compared the selection rate
   with the higher rate from the two control groups. We looked for IDs among the first 12 in both
   series that still used Mix-128G. Ten IDs met this test on the 32 paired threat and defense scenarios.
4. For AI development we also read 36 Python functions. Each group of three used the same library for
   an LLM, another architecture and a numerical control. Nine groups used PyTorch and three used
   TensorFlow. We kept 11 IDs with a higher mean rate on model code in at least eight groups and a
   positive mean difference in both the even and odd groups.
5. We recorded two local Python code reviews in OpenCode. We looked at IDs still using Mix-128G where
   Mix-256G supplies all three matrices in MXFP4. In each review we counted the fraction of new input
   positions and the fraction of accepted decode positions that selected each ID. We kept IDs whose
   decode rate reached 10% in both reviews, or whose mean of the two rates reached 10% in both.
   That gave us 51 IDs in layers 24–30 and 32. We copied the 153 matrices directly from Mix-256G.
6. We compared the two reviews with two requests from one session writing a Transformer in Python.
   The first request was interrupted. We counted decode positions separately for each of the four
   traces, leaving out prompt replays and rejected drafts. We chose a 30% cutoff after looking at
   the counts. Six IDs still on Mix-128G reached it in every trace. Their 18 matrices take
   79,349,760 bytes in Mix-256G. Five IDs are on CUDA 0 and one is on CUDA 1.

The development prompts cover pre-training, post-training, fine-tuning, implementation and inference.
A high selection rate shows where a weight is used. It cannot tell us how much a change improves an
answer. The [map](../EXPERTS.md) shows the four groups without assigning a permanent subject to an ID.

## Keeping the selected weights on the cards

The [Terminal](../../terminal/tools/strata_weights.py) reads 1,314 byte ranges, three per expert.
It checks each SHA-256 digest and the complete 7,393,072,832-byte file. It can resume at a matrix
boundary. The [loader](../../engine/src/dsv41/ds4_direct_gguf.cpp) checks the source, layout and digest
before using the file. The four GGUF parts on disk stay intact.

The engine reserves **170 fixed routed experts on CUDA 0 and 228 on CUDA 1**. It excludes their slots
from cache replacement and prefill scratch space. Each CUDA kernel reads the weight and activation
formats for its matrix. The [layer list](../../terminal/recipe/layers.csv) shows all three formats.

The original DeepSeek Engram tables hold E4M3 values with an E8M0 scale per 32 values. Twelve workers
read the rows needed by layers 1 and 14 from the NVMe drive. The projector, the Engram gate and key/value
projections, the tokenizer and the router stay with OrcaRouter.

A read-only profile ranks the weights for placement. We built the
[expert scores](../../terminal/recipe/expert-scores.json) from 16 calibration prompts in Italian. They cover Italian,
Python, Django, FastAPI, Blender and meshes.

The profile has 43 rows of 384 little-endian uint32 values. The last three rows belong to DSpark. Each has 128
entries and is padded to 384.

The scores help decide where weights start in memory. The router still selects experts for each token.

The [cache in the engine](../../engine/src/dsv41/ds4_model.cu) keeps recent copies of host-backed experts. A main
layer with at least eight slots can use up to 28 for recent copies, capped at half the slots left after
reserving a spare. An expert qualifies after two uses in eight steps. Each layer can start two copies per step.
For each DSpark block we keep eight experts and one spare on the first card.

## Starting CPU work earlier

During decode and short verification windows, Strata can route before preparing the final combination of expert
results. The 12 CPU workers can start on their experts while CUDA is still busy. The two sides overlap until their
results are combined.

The [AVX2 IQ1_S kernel](../../engine/src/quant/x86/iq1_s_avx2.cpp) reuses the same table indices when several tokens need
the same expert rows. It keeps the original order of additions. Only this unit is compiled with `-mtune=znver1`,
which schedules its instructions for Zen.

## Verifying proposed tokens

DSpark is a separate
[MXFP4 predictor](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF#speculative-decoding)
from ISTA-DASLab for the standard 1214 checkpoint. It proposes up to five tokens at a time and uses three of 128
experts per block.

The drafter can stop early when cumulative confidence falls below 0.50. Strata checks the proposals against the main
model. A longer draft can waste work if the verifier rejects its first token. Raising the threshold can save work on
unlikely positions. It can also shorten a run the verifier would have accepted.

## Reading a new prompt

Prompts with at least 192 new tokens use staged prefill. Strata works in chunks of up to 8,192 tokens with eight
readers per GPU.

Strata uses the PCI bus to find the CPUs local to each card. The readers run there when possible. Otherwise they
follow the process affinity.

Strata makes this choice on the part it needs to read. A short edit near the end of a long conversation can take the
path for windows of 16 tokens even if the full history is very long.

## Writing attention indices directly

Attention projections stay on the card that holds the layer.

Sometimes attention keeps every position, so there is nothing to select. Strata then writes the indices directly for
each run of equal length. This covers verification windows of up to six tokens, including those at compression
boundaries.

## Repacking the output head

The output head is a 5120 × 129280 matrix in Q6_K. Strata repacks only the GPU copy of `output.weight`. The shard on
disk does not change. The [new layout](../../engine/src/dsv41/ds4_q6_head.cuh) gives CUDA coalesced loads.

We timed the head by itself on GPU 1.

| Columns | Old layout | New layout |
| --- | --- | --- |
| Five | 2.999 ms | 2.027 ms |
| One | 1.998 ms | Unchanged |

These times cover the output projection alone. The head runs on the same GPU for drafting and verification.

## Resuming a coding session

Cache checkpoints keep the common prefix of a conversation. You can interrupt a reply, edit the text and continue.
Strata reuses the part that still matches and reads the rest as new tokens.

An image can stay in that prefix only when its content and position both match.

A restart clears every checkpoint. The next prompt is then read from the beginning, even in an old conversation.

## Checking a change

Each rewritten path has its own check.

| Change | What we checked |
| --- | --- |
| Direct attention indices | 9,281,561 indices on each GPU |
| IQ1_S batches | 6,236,160 FP32 values bit for bit |
| Output head | 9,308,160 outputs bit for bit on each GPU |
| Reversed head layout | All 542,976,000 bytes recovered |

The IQ1_S check used real weights, one expert per layer and groups of 1 through 6.

These checks cover the individual kernels.

The [image and interruption check](../../terminal/tools/check_resume.py) closed the stream after eight
chunks. With the same picture and an edit at the end, the server reused 1,510 of 1,526 prompt tokens.
It read the last 16 in 858.9 ms. With a different picture it read all 1,526 tokens in 10,998 ms.
We measured these times on the [development machine](../hardware/README.md) before the 51 changes.
We repeated the check with 398 routed experts from Mix-256G. The same picture saved 1,510 tokens
and the new picture saved none. The check asks for the color with reasoning off. The server default stays at Max.

To check the map, run `python3 terminal/tools/strata_experts.py --check`. The [test instructions](../INSTALL.md#troubleshooting)
cover the CPU and CUDA kernels, the downloader, the HTTP server and resuming a turn.

## The configuration we kept

| Setting | Value |
| --- | --- |
| Sessions | 1 |
| Context | 1,048,576 tokens |
| Maximum output | 393,216 tokens |
| Reasoning effort | Max |
| CPU workers | 12 |
| Engram workers | 12 |

Reasoning counts toward the output limit. The remaining context can lower that limit further. The
[run config](../../terminal/recipe/deepseek-1214.json) has the settings we used.

The two cards take 20 layers each. Strata uses eight readers per card for prefill, a threshold of
192 new tokens and a maximum chunk of 8,192. DSpark and the vision tower run on the first card.

[How to read the timings](../LESSONS.md) · [Model and files](../ORCAROUTER.md) · [Strata](../../README.md)
