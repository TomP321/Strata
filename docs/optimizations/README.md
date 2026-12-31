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

### Loading expert weights at startup

The gate, up and down matrices of one expert can be far apart in a GGUF file. On a single Linux
machine with one NUMA copy group, eight threads load the experts for the GPUs and then for the CPU.
For the CPU copies, Strata assigns the RAM slots first and reads the matrices in file order.
The weights and their positions in memory stay the same.

The [reader](../../engine/src/dsv41/ds4_os.hpp) uses the page cache for a matrix already in RAM
and tries `O_DIRECT` for the others. If the file system lacks direct I/O or a read fails, it
uses the buffered descriptor.

With the single-node recipe, Strata asks Linux to read 32 MiB ahead in 128 KiB ranges while it
[checks the selected weights](../../engine/src/dsv41/ds4_direct_gguf.cpp) and loads the dense
tensors and token embeddings. It still checks the SHA-256 digest of the entire file before
applying any replacement. Set `DS4_COPY_DIRECT=0` to turn off these hints and restore the
previous order and twelve readers on one machine.

In combined mode each host reads its own layers from its local drive. On a first stage with
one NUMA copy group and `DS4_COPY_PIN=1`, the same window covers the dense weights, Engram
scales and mapped pages before CUDA registers them. For GPU experts in the base GGUF files,
the loader requests all three matrices together. `DS4_COPY_DIRECT=0` disables these hints.
The server keeps its existing two-group copy path.

We timed the single-machine service on the [Xeon with a PNY CS1030](../hardware/README.md#cold-starts-on-one-xeon).
Before each start, `fincore` reported zero cached pages across the nine model files. The engine
copied 14,279 CPU experts (104.9 GB) into RAM. Total time runs from starting the service until
`/health` returned `loaded: true`, including the copy and warm-up.

| Cold start | Copy into RAM | Total time |
| --- | ---: | ---: |
| Previous order, buffered reads | 426.7 s | 482.77 s |
| File order, first run | 68.1 s | 110.15 s |
| File order, second run | 84.2 s | 125.13 s |

Both runs in file order read 127.25 GB from the drive. The difference in startup time was
mostly in the RAM copy. These timings depend on the drive and exclude prompt processing and generation.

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

Prompts with at least 192 new tokens use staged prefill. Strata works in chunks of up to 8,192 tokens with four
readers per GPU.

Strata uses the PCI bus to find the CPUs local to each card. The readers run there when possible. Otherwise they
follow the process affinity.

Strata makes this choice on the part it needs to read. A short edit near the end of a long conversation can take the
path for windows of 16 tokens even if the full history is very long.

With `DS4_LOCAL_PREFILL_PAIR=1`, both RTX 4060 Ti cards can work on the same layer. Before the first
chunk reaches layer 20, the second card helps the first. Once the first card has sent the last chunk,
it can help the second. In between, the two cards work on different chunks as usual.

The card that owns the layer sends whole batches of experts to the other card. Each uses its own
PCIe link to read weights from RAM. The helper sends back FP32 rows through a spare hand-off buffer.
The owner adds the rows in the original order. This keeps the same six picks per token and the same
batch boundaries. A layer that needs a weight from disk for the helper's share stays on its own card.

The setting also lets the prompt kernels reuse the FP16 copies of activations and projections, and
score two index keys per thread on long contexts. The light experts still take their inputs from FP32.

The [recipe](../../terminal/recipe/deepseek-1214.json) turns this on for the two cards. To return to
the previous settings, set `DS4_LOCAL_PREFILL_PAIR` to `"0"` and `DS4_READERS` to `"8"` in the recipe
and restart Strata. The engine leaves pairing off when the variable is absent.

### Reading Engram rows from NVMe

On Linux with one NUMA copy group, the [reader](../../engine/src/dsv41/ds4_engram_io.hpp)
sorts batches of at least 1,024 missing MXFP8 rows by file offset during single-machine prefill.
Each worker asks Linux for up to 32 rows and their scales ahead of the checked reads. The
reader keeps the original row indices for repeated tokens and cache insertion. Set
`DS4_EG_PREFETCH=0` to skip sorting and read-ahead. Decode keeps its original order.

We ran the same requests on the Xeon with the PNY CS1030, starting each run with the nine
model files cold. After the [image and resume check](../../terminal/tools/check_resume.py),
we sent three synthetic text prompts in the order shown. All three reused zero prefix tokens
and produced the same answers in both runs. Times cover prefill only.

| Prompt | Original order | File order with read-ahead |
|---|---:|---:|
| 1,000 tokens, code | 42.91 s | 8.18 s |
| 1,000 tokens, words and numbers | 42.47 s | 7.85 s |
| 8,192 tokens, code | 162.07 s | 29.78 s |

On the long prompt the two Engram layers spent 141.03 s waiting for rows in the first
run and 8.66 s in the second. These are single runs on a drive with variable latency.

### Prefill on the two RTX 4060 Ti cards

On 29 December 2026 we ran the same 13 prompts four times in A–B–B–A order. A was the installed
engine with the [previous sources](https://github.com/TomP321/Strata/tree/4d6946db0e4998838f839283220eeaf5b46dbe05/engine/src)
and eight readers per card. B used [the new engine](https://github.com/TomP321/Strata/commit/632ce12b8f19e18cddf9009b363407969adca0a8)
with pairing and four readers per card. We used the Threadripper 1920X, 128 GiB of RAM, two 16 GiB
cards on PCIe 3.0 ×8, Ubuntu 26.04.1, driver 580.196.11 and CUDA 13.0.88.

Each run loaded the model, warmed it up and read 29,179 new tokens. We kept the recent expert cache
and turned off prefix reuse. The table shows mean prefill times after warm-up. Rates divide total
new tokens by total prefill time.

| New tokens | A seconds | B seconds | A tokens/s | B tokens/s |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 3.91 | 4.20 | 32.7 | 30.5 |
| 192 | 5.49 | 3.13 | 35.0 | 61.3 |
| 384 | 7.62 | 4.59 | 50.4 | 83.6 |
| 512 | 8.33 | 5.08 | 61.5 | 100.8 |
| 681 | 9.64 | 5.94 | 70.6 | 114.7 |
| 1,024 | 11.09 | 6.89 | 92.3 | 148.5 |
| 2,048 | 14.40 | 9.44 | 142.3 | 217.1 |
| 4,096 | 20.90 | 13.95 | 196.0 | 293.7 |
| 8,192 | 31.94 | 22.32 | 256.5 | 367.1 |
| 9,000 | 33.30 | 23.99 | 270.3 | 375.2 |

Across all 13 prompts, including three OpenCode requests, prefill went from **162.4 to 243.5 tokens/s**.
The 128-token case took 0.29 s longer on the window path. On the OpenCode requests (942, 1,018 and
962 tokens), mean time to the first token at the engine fell from 11.01 to 6.77 s. With DSpark,
temperature zero and 192 tokens generated per request, decode went from **21.81 to 20.94 tokens/s**.
The mean time for a complete request fell from 19.82 to 15.94 s. Generated sequences varied between
runs of each engine with the recent expert cache on.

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

## One session on four cards

The [combined server](../INSTALL.md#run-one-session-on-two-machines) splits the 40 layers
at the input of layer 20. Both machines have the files. Each loads its part of the model.

| Machine | CUDA 0 | CUDA 1 |
|---|---|---|
| First stage | Layers 0–9 | Layers 10–19 |
| Server | Layers 20–29 | Layers 30–39 |

Layer 20 starts its own compressed keys, index and candidate set. The first stage sends
four vectors of 5,120 floats and eight mixing coefficients per position, 81,952 bytes in
all. Both stages keep the KV rows of their own layers. The [link](../../engine/src/dsv41/ds4_stage.cpp)
uses the standard input and output of a single SSH process. It checks the position and
sequence number at each handoff.

During prefill the first stage can work on the next block while the link carries the
previous one and the server processes an earlier block. The link packs the common
exponents of the floats and preserves every bit, including the sign and mantissa.
Only new prompt tokens enter the split. With the usual buffer size, 1,000 tokens
become two blocks of 500 and 8,192 become four of 2,048. An odd row goes to the
earlier block. The first stage requests missing Engram codes for layers 1 and 14
from the server while both cards are busy. It applies the Engram gates locally.

Experts with just a few rows can run on the CPU alongside the two local GPU batches.
The [AVX2 path](../../engine/src/quant/x86/iq1_s_pack_avx2.cpp) prepares a copy of
frequently used IQ1 weights in RAM. The GPU still reads the original blocks. The
server combines the six results in router order regardless of when they arrive.

On one NUMA node the engine can register read-only ranges of the mapped weights
for direct uploads. With two nodes it divides each matrix by rows. The optional
CPU layout shares a memory budget with the Engram scales. It accounts for pinned
file pages still reported as available, leaves 24 GiB for other allocations and
shrinks or skips the extra layout when memory is tight.

DSpark reads the hidden states entering layers 37, 38 and 39. The server keeps the drafter, checks the
proposals and tells the first stage how many positions to keep. Each layer still selects six
of its 384 routed experts. The other card in the same machine can compute the shared expert
while the layer's card and CPU process those six. The stages keep matching live checkpoints.
Saving a half-session to disk is disabled in this mode.

During decode the server sends the known token while DSpark drafts the next ones.
The [combined recipe](../../terminal/recipe/combined-1214.json) sets
`DS4_STAGE_DECODE_EG=1` on the server. It reads the known token’s Engram rows
while drafting, then sends the rows for the proposed tokens. Each host reserves
space for the two scale tables (5.72 GiB total per host) before packing CPU experts
when the memory budget allows. If the first stage has faster random reads, set
`DS4_STAGE_DECODE_EG` to `"0"` in the same recipe on both hosts and restart the pair.

Successive positions can then run on different cards. If a draft is rejected, the
server finishes reading the first stage's replies and both stages restore their own
window and compressed attention state to the last accepted position.

With the same weights, prompt blocks and expert placement, compare the tokens and
the FP32 logits used to accept or reject them. Different block sizes and changing cache
contents can select different matrix kernels and change the rounding. For a single
reply, measure the time between the first and last tokens. Divide the number
of tokens after the first by that time. Report the wait for the first token separately.
Long prompts move more data over the link. The decode rate depends in part on how many
proposals the main model accepts.

We timed three streamed replies with the Xeon as the first stage and the Threadripper
as the server. Both [hosts](../hardware/README.md) had two 16 GiB RTX 4060 Ti cards.
We sent one request at a time from the server with temperature zero and reasoning off.
Each prompt included synthetic data, reused zero prefix tokens and generated 384 tokens.
Time to first text includes prefill. The decode rate uses the next 383 tokens.

| Request | Input tokens | First text | Decode (tokens/s) | Drafts accepted / offered |
|---|---:|---:|---:|---:|
| Inventory in Python | 1,001 | 2.54 s | 51.2 | 303 / 331 |
| Graph databases in Italian | 1,000 | 2.41 s | 35.7 | 167 / 206 |
| Circular queue in C++ | 1,001 | 2.44 s | 45.7 | 301 / 344 |

## Checking a change

Each rewritten path has its own check.

| Change | What we checked |
| --- | --- |
| Direct attention indices | 9,281,561 indices on each GPU |
| IQ1_S batches | 6,236,160 FP32 values bit for bit |
| Output head | 9,308,160 outputs bit for bit on each GPU |
| Reversed head layout | All 542,976,000 bytes recovered |
| [Sharing batches between cards](../../engine/tests/dsv41/ds4_flow_test.cpp) | 3,048,296 splits and 16 RAM copy tests |
| [Reading expert matrices on Linux](../../engine/tests/dsv41/ds4_flow_test.cpp) | Unaligned offsets, short reads, cache hits and buffered fallback |
| [Reading Engram rows on Linux](../../engine/tests/dsv41/ds4_flow_test.cpp) | 2,048 shuffled rows, cached scales, short reads and invalid file indices |
| [Checking the selected weights](../../engine/tests/dsv41/ds4_q10_test.cpp) | A change to the last byte is rejected with and without read-ahead |
| [Prefill kernels](../../engine/tests/dsv41/ds4_prefill_test.cu) | Router, index scores, attention, six IQ formats and expert sums on each GPU |

The IQ1_S check used real weights, one expert per layer and groups of 1 through 6.

We also ran 18 requests on the full model with expert placement fixed. We rebuilt both engines with
GCC 13.4.0 and CUDA 13.0.88. All 552 rows of 129,280 FP32 logits matched bit for bit, as did the
500 generated tokens. These requests included greedy and speculative decoding.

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

The two cards take 20 layers each. Strata uses four readers per card for prefill, a threshold of
192 new tokens and a maximum chunk of 8,192. DSpark and the vision tower run on the first card.

[How to read the timings](../LESSONS.md) · [Model and files](../ORCAROUTER.md) · [Strata](../../README.md)
