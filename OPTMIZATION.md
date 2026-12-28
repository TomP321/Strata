# How we tuned DeepSeek-V4.1-Flash-1214 Abliterated Mix-128G on two RTX 4060 Ti cards

[Italiano](docs/lang/OPTMIZATION.it.md) · [Install](docs/INSTALL.md) · [Run config](terminal/recipe/deepseek-1214.json) · [OpenCode results](docs/LESSONS.md) · [OrcaRouter](docs/ORCAROUTER.md)

[Hardware](#what-we-ran) · [Setup](#before-the-first-start) · [Experts](#getting-the-experts-ready) · [Routing](#starting-cpu-work-earlier) · [DSpark](#verifying-proposed-tokens) · [Prefill](#reading-a-new-prompt) · [Attention](#writing-attention-indices-directly) · [Output head](#repacking-the-output-head) · [Resume](#resuming-a-coding-session) · [Checks](#checking-a-change) · [Configuration](#the-configuration-we-kept) · [Decode](#where-one-token-spent-its-time)

This is an independent build of Strata for DeepSeek-V4.1-Flash-1214 Abliterated Mix-128G. We tuned it for one
session on two 16 GiB cards. In the short runs, decode went from **16.96 tokens/s** on the original engine with MTP
off to **26.01 tokens/s** with this recipe. The [complete Python tasks](docs/LESSONS.md) take much longer and give a
different rate.

Routing now starts earlier, so CPU and CUDA work can overlap. The CPU kernel processes expert rows in batches.
Attention writes its indices directly when it keeps every position. The output head has a new layout on the GPU.

If the editor seems to start over after an interrupt, [check the prefix first](#resuming-a-coding-session). If each
new token arrives slowly, follow [one token through the engine](#where-one-token-spent-its-time).

## What we ran

We ran Linux on a Threadripper 1920X with two NUMA nodes, 128 GiB of DDR4 and an NVMe drive. Both cards run CUDA at
stock clocks on PCIe Gen 3 ×8.

| Placement | GPU 0 | GPU 1 |
| --- | --- | --- |
| Main layers | 0–19 | 20–39 |
| Other parts | BF16 vision, DSpark blocks 40–42 | Output head |
| Resident experts at startup | 894 | 1,084 |

The [startup report](engine/src/dsv41/ds4_model.cu) counts 1,978 resident experts. Of those, 1,954 belong
to the main layers and 24 to DSpark. The 27 slots reserved for DSpark include three spares, one per block.
The report excludes spare slots and recent copies. The other 13,766 experts have backing storage in RAM.
See the [layer table](terminal/recipe/layers.csv) for the formats.

## Before the first start

1. Follow the [install guide](docs/INSTALL.md).
2. Reserve 234,049,771,552 bytes for the model shards, the matching vision file and the DSpark predictor.
3. Keep the second shard on NVMe. It holds the IQ4_NL Engram weights. Twelve Engram workers read them only when
   layers 1 and 14 need them.
4. Start from the supplied [run config](terminal/recipe/deepseek-1214.json).

## Getting the experts ready

At each main layer the router picks six of 384 experts per token. One shared expert also runs. The shared expert
uses Q5_K and the router stays in F32.

A read-only profile ranks the weights for placement. We built the
[expert scores](terminal/recipe/expert-scores.json) from 16 calibration prompts in Italian. They cover Italian,
Python, Django, FastAPI, Blender and meshes.

The profile has 43 rows of 384 little-endian uint32 values. The last three rows belong to DSpark. Each has 128
entries and is padded to 384.

The scores help decide where weights start in memory. The router still selects experts for each token.

The [cache in the engine](engine/src/dsv41/ds4_model.cu) keeps recent copies of host-backed experts. A main
layer with at least eight slots can use up to 28 for recent copies, capped at half the slots left after
reserving a spare. An expert qualifies after two uses in eight steps. Each layer can start two copies per step.
For each DSpark block we keep eight experts and one spare on the first card.

## Starting CPU work earlier

During decode and short verification windows, Strata can route before preparing the final combination of expert
results. The 12 CPU workers can start on their experts while CUDA is still busy. The two sides overlap until their
results are combined.

The [AVX2 IQ1_S kernel](engine/src/quant/x86/iq1_s_avx2.cpp) reuses the same table indices when several tokens need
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
disk does not change. The [new layout](engine/src/dsv41/ds4_q6_head.cuh) gives CUDA coalesced loads.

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

These checks cover the individual kernels. We checked answers separately on
[ten Python tasks with OpenCode](docs/LESSONS.md).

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
[run config](terminal/recipe/deepseek-1214.json) has the settings we used.

In the [shipped recipe](terminal/recipe/deepseek-1214.json) the prompt takes the chunked path from
192 new tokens. There are eight readers per card. With six readers and the switch at 320 tokens,
the 4,096-token read took 18.078 seconds. Switching back to eight and 192 brought it to 17.328 seconds.
The two runs changed both settings. With 224 tokens the read fell from 6.813 to 5.701 seconds.
With 288 it fell from 9.005 to 6.192 seconds. At 512 the two were close, 7.307 and 7.326 seconds.

We repeated the same short requests with the packed Q6_K head, the Zen AVX2 code and DSpark.
The [counts and times](benchmarks/speed.csv) give the rates below. We used Max effort, top_p 1.0 and seed 4175. The
client stopped each decode stream at a target length. We divided all the generated tokens by the total time spent in
decode. The first two runs used the
unmodified v0.2.40 engine on the same Mix-128G weights.

| Engine | MTP | T=0, 6 tasks (tok/s) | T=1, 4 tasks (tok/s) | Generated tokens | Decode (s) | Tokens/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| v0.2.40 | Off | 16.65 | 17.49 | 3,359 | 198.004 | 16.96 |
| v0.2.40 | On | 13.30 | 13.38 | 3,388 | 254.181 | 13.33 |
| This build | On | 26.16 | 25.79 | 3,392 | 130.388 | 26.01 |

A short OpenCode check read 3,388 tokens in 16.718 seconds, then generated 700 at 23.20 tokens/s.
The next request reused 4,088 tokens, read 50 in 1.345 seconds and generated 73 at 23.4 tokens/s.
The turns took 48.10 and 5.47 seconds end to end. We checked the Python function on 1,556 inputs.
For the time spent on complete programs and the results for each answer, see the
[ten longer OpenCode tasks](docs/LESSONS.md).

To check the packed head without weights, follow the [CUDA test instructions](docs/INSTALL.md#troubleshooting).
The test compares every output bit with the original matvec for one through eight columns on synthetic rows
and checks that reversing the layout recovers the input bytes.

For the 4,110-token follow-up to the long prompt, the original engine read all 4,110 tokens again. With prefix
checkpoints Strata reused 4,080 and read 30 in 0.999 seconds. A small edit can save more time here than a change in
decode speed.

## Where one token spent its time

Here is the last four-prompt run at temperature 1.0. We counted 1,293 emitted tokens in
50.139 seconds. A draft can be rejected after the CPU has already done work for that position.
We charged that work to the tokens that came out.

| Measurement | Per emitted token |
| --- | ---: |
| Decode, elapsed | 38.78 ms |
| Drafting | 5.31 ms |
| Verification | 30.87 ms |
| CPU expert work | 20.57 ms |
| Of which, IQ gate and up | 11.84 ms |
| Of which, IQ down | 6.17 ms |

The CPU work overlaps the GPU work inside a draft or a verification. Adding the CPU time to those
two rows would count some work twice. This is why we worked on the host dot products as well as CUDA.
The cards served 79.2% of routed lookups in this sample. Of 1,022 draft tokens, 692 were accepted.
These are different counters. A token can hit the GPU cache at every layer and still be rejected.
