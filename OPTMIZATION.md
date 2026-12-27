# How we tuned DeepSeek-V4.1-Flash-1214 on two RTX 4060 Ti cards

[Italiano](docs/lang/OPTMIZATION.it.md) · [Run config](terminal/recipe/deepseek-1214.json) · [OpenCode results](docs/LESSONS.md) · [OrcaRouter](docs/ORCAROUTER.md)

[Hardware](#what-we-ran) · [Decode](#where-one-token-spent-its-time) · [Experts](#getting-the-experts-ready) · [CPU](#starting-cpu-work-earlier) · [GPUs](#sharing-the-attention-projections) · [NVMe](#keeping-engram-reads-off-the-critical-path) · [Results](#what-changed-in-short-decode-tests) · [Prefill](#reading-a-new-prompt) · [Resume](#resuming-a-coding-session) · [Checks](#checking-a-change)

On our deployed **GSQ-RCO** build we saved **27.275 seconds** on an edited 8,236-token prompt by reading only the last 60 tokens.
On five longer OpenCode jobs Strata generated **82,506 tokens in 4,351.90 seconds**, or **18.96 tokens/s**.
These measure different parts of a coding session. If the editor seems to start over after an interrupt,
[check the prefix first](#resuming-a-coding-session). If each new token arrives slowly, start with the
[work per token](#where-one-token-spent-its-time).

## What we ran

We used a Threadripper 1920X, 12 physical cores on two NUMA nodes, 128 GiB of RAM, a 512 GB NVMe drive
and two 16 GiB RTX 4060 Ti cards on PCIe Gen3 ×8 each. We tuned for one active conversation. The
BF16 vision tower stays on CUDA 0. Reasoning defaults to **Max**. MTP is off. The server allocates
1,048,576 tokens of context and allows up to 393,216 tokens for reasoning and the answer within that
space. We did not fill the entire context in these tests.

| | [GSQ-RCO IQ2_XXS](docs/DEEPSEEK41.md) | [OrcaRouter Abliterated Mix-128G](docs/ORCAROUTER.md) |
| --- | --- | --- |
| Where it runs | Terminal in this checkout | Separate local build |
| Router weights | BF16 | F32 |
| Engram at layers 1 and 14 | Original MXFP8 files | IQ4_NL in GGUF part 2 |
| Attention rows shared during decode | Q5_K | Q4_K and Q5_K |
| Initial expert scores | Fixed profile shipped with the recipe | Start unranked and collect a separate profile |

Unless marked Mix-128G, the timings below come from the deployed **GSQ-RCO** build. We checked the
published sources separately. A change of weights changes expert traffic, memory use and generated text.
The measurements on one build cannot predict the speed or accuracy of the other.

## Where one token spent its time

A token runs through 40 layers in order. CUDA 0 runs layers 0–19. CUDA 1 runs layers 20–39 and the
output head. One token needs the previous layer's output before it can move on. Adding up the two
utilization percentages tells us little about how long this chain takes.

We traced a 91-token Python prompt with Nsight Systems after moving the CPU wait and before splitting
the attention projections. We counted 128 complete decode steps, leaving out the first token from prefill.

| Part of the trace | Mean ms per token | What we looked at next |
| --- | ---: | --- |
| GPU waiting for CPU experts | 16.273 | Which experts miss VRAM and how early the CPU can start |
| Three attention projections | 12.517 | Whether the other GPU can return whole rows in time |
| Routed experts on the GPU, gate/up and down | 6.599 | How much GPU work overlaps the CPU |
| Shared experts | 3.781 | Work done for every token |
| Gap between layers 19 and 20 | 0.103 | Cost of handing the token to the other card |

These entries cover selected parts of the trace. The mean interval between successive embeddings was
54.220 ms over 127 intervals. CPU work overlaps the GPU wait. Adding that work again would count time
twice. The wait kernel itself can make a card look busy. We took the throughput measurements with the
profiler off. At 20 tokens/s the budget for a complete step is **50 ms**.

## Getting the experts ready

Every layer selects six of 384 routed experts and also runs a shared expert. That makes 240 routed
lookups per token among 15,360 layer and expert pairs. The scores decide where to store the weights.
The router still chooses all six experts from the input at each layer.

We gave the earlier coding profile half the weight. Three separate calibration runs shared the other
half equally. They contributed 516 Python, 514 JavaScript and 519 SQL decode steps. We normalized
the counts within each run so that a longer answer would carry no extra weight. We kept the four
timed prompts below out of calibration. The [Terminal](terminal/strata.py) checks the digest of the
resulting 40 × 384 scores, stored as 61,440 bytes, and opens the profile read-only. Mix-128G starts
with its own empty profile because the router can select different experts for the same text.

On the test machine the [fixed scores](terminal/recipe/expert-scores.json) put 715 experts on CUDA 0
and 734 on CUDA 1. Of the rest, the engine copied 12,934 into RAM across two NUMA nodes and read 977
in place from the files. A file read may hit the Linux page cache. Counting it as a physical SSD read
would overstate disk traffic.

The [cache in the engine](engine/src/dsv41/ds4_model.cu) also keeps recent copies of CPU experts.

- `DS4_RECENT=28` sets the upper bound per layer. The space available in that layer can lower it.
- An empty slot can take an expert after one use. Once full, the cache looks for two CPU uses in
  the last eight steps (`DS4_RECENT_NEED`, `DS4_RECENT_WIN`). Frequent candidates go first.
- `DS4_RECENT_FILLS=2` limits new copies per layer per step. A replacement takes the least recently
  used eligible slot. The copy in RAM stays available.

The fixed slots held 9.4% of all routed experts. With the recent copies, **76.62%** of lookups during
decode on the first long Python job hit VRAM. Check the hit rate on your own workload. Freeing space
for more recent entries can displace an expert that was already useful on every turn.

## Starting CPU work earlier

1. **Publish the choices.** With `DS4_LOCAL_ROUTE_FIRST=1`, the single-token path sends the router's
   choices to the host before computing the independent feed-forward mixing coefficients. The CPU
   can start fetching rows while the GPU runs the shared and resident experts.
2. **Divide the rows.** Twelve CPU workers take blocks of 32 rows (`DS4_LOCAL_CPU_ROWS=32`).
   The [AVX2 kernel](engine/src/quant/x86/fast.inc)
   expands the packed signs for IQ1_M with byte shuffles. The [dispatcher](engine/src/dsv41/ds4_gg_cpu.cpp)
   selects this path for one token, at least 32 rows and a width of 5,120 or 2,304. Other shapes keep
   their existing path. In 36 paired runs on synthetic mixed-format experts the median speed gain was
   3.03% for the CPU calculation alone. The new path won 26 pairs.
3. **Wait at the sum.** With `DS4_LOCAL_WAIT_COMBINE=1`, the GPU can quantize activations and run
   the down projection while the host works. [`moe_down`](engine/src/dsv41/ds4_gguf.cu) checks the
   matching sequence number and keeps the memory fence immediately before it combines the results.
   The order of the sum stays the same. The chunked prefill path has its own schedule.

Two more changes cut work on the [CUDA path](engine/src/dsv41/ds4_model.cu). The GSQ-RCO router keeps
BF16 weights and expands them to FP32 in registers. For 20 routers this took 75 MiB per card, down from
150 MiB. All 1,893,888 logits in a synthetic comparison matched bit for bit. Mix-128G keeps its F32
router. When attention would retain **every** key, `DS4_LOCAL_FULL_INDEX=1` writes the ordered indices
directly. The engine still updates the KV cache and scores the keys when it must choose a subset.

## Sharing the attention projections

The card that owns a layer keeps its full matrices for prefill. During single-token decode
`DS4_LOCAL_DUO=7` lets it send the last quarter of three projections to the other card. These are
the exact sizes in [`duo_init` and `duo_mv`](engine/src/dsv41/ds4_model.cu).

| Projection | Output rows | On the other GPU | GSQ-RCO | Mix-128G |
| --- | ---: | ---: | --- | --- |
| `attn_q_b` | 32,768 | 8,192 | Q5_K | Q4_K |
| `attn_output_a` | 8,192 | 2 complete groups of 1,024 | Q5_K | Q5_K |
| `attn_output_b` | 5,120 | 1,280 | Q5_K | Q4_K |

The other GPU reads its FP32 input through mapped host memory. CUDA events order the transfers
and the owner copies the returned rows into their final positions. Each dot product stays on one
card. This avoids a second reduction across cards.

- **Time.** In an isolated Q5_K test the three projections took 314.72 and 316.01 µs per layer
  on the respective owners. With the split they took 244.74 and 246.13 µs. That would save about
  2.8 ms over 40 layers if everything else stayed equal.
- **Space.** The extra Q5_K weights took 385 MiB per card. We lowered the requested reserve from
  448 to 384 MiB and the fixed expert count still fell from 1,550 to 1,449. More CPU work can consume
  the time saved on attention.
- **Check.** With `DS4_LOCAL_DUO_CHECK=1`, the first use of each projection also runs the full matrix
  on its owner. The GSQ-RCO run matched all 1,843,200 FP32 values across 120 projections. On Mix-128G
  we tested the downloaded matrices separately with synthetic inputs in both directions. All
  3,686,400 values matched. These checks cover the projections alone.

## Keeping Engram reads off the critical path

The engine reads rows for layers 1 and 14 with 12 threads. On a compatible single-chunk prompt
`DS4_LOCAL_SINGLE_EG=1` lets it prepare the second set of rows while earlier layers run. A small
read can still hold up a whole layer. We checked latency after an idle period as well as MB/s.

On the Patriot P320 we saw long pauses just beyond the controller's 100 ms idle threshold. We
repeated the same random reads with a 105 ms gap between batches, changing only the controller's
latency tolerance and then restoring it. Each row covers 24 batches.

| Latency tolerance | Median batch time | Batches over 20 ms |
| --- | ---: | ---: |
| 100,000 µs | 83.01 ms | 21 |
| 0 µs | 1.82 ms | 0 |
| 100,000 µs restored | 82.91 ms | 22 |

This measured idle wake-up on one drive. Most tokens do not encounter that pause. The local service
requests low latency on that controller while it runs and restores the previous setting on exit.
This can raise idle power. The public installer leaves the drive's power settings alone.

## What changed in short decode tests

We sent the same four prompts directly to the server at temperature 0 and seed 4175. Two were Python,
one JavaScript and one SQL. We excluded calibration and warm-up. No prompt reused a prefix. The test
client closed the stream near 512 generated tokens if the answer was still running. Rows build on
the previous settings. Each rate divides total generated tokens by total decode time for that set.

| Change | Generated | Decode (s) | All four (tok/s) | Python pair (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Coding profile, up to 28 recent experts | 1,803 | 103.6831 | 17.39 | 17.64 |
| AVX2 rows | 1,898 | 105.4463 | 18.00 | 17.96 |
| Wait at the sum | 1,850 | 97.7449 | 18.93 | 18.81 |
| NVMe latency setting (local service only) | 1,849 | 96.1822 | 19.22 | 19.32 |
| BF16 router, earlier routing and direct indices | 1,840 | 93.5571 | 19.67 | 19.80 |
| Split the three projections and adjust the reserve | 1,871 | 97.1637 | 19.26 | 19.997 |

The last Python pair generated 1,046 tokens in 52.308 s, just under 20 tokens/s. We kept the split
for Python and OpenCode. It cost throughput on the four-prompt mix. Two short OpenCode turns went
from 346 tokens at 18.14 tok/s to 743 at 18.61 tok/s. Output lengths and expert choices varied. Each case ran once, the NVMe change
used a warm server, and some rows changed several settings together. Use these results to pick a
comparison to repeat. The [five longer jobs](docs/LESSONS.md#7-report-rates-with-the-counts-behind-them)
give a better picture of sustained decode.

## Reading a new prompt

Prefill can touch many experts in one layer. The engine first prepares weights in RAM and then
transfers batches to a ring of slots in VRAM. `DS4_LOCAL_STAGE_X2=1` doubles the host slots per device
while keeping the device ring and batch boundaries unchanged. We saw 32 host slots and 16 device slots
per card with GSQ-RCO. The extra staging cost about 313 MiB of RAM in total.

Eight prompts from 127 to 8,236 tokens took 116.722 s of prefill with the smaller buffers and
115.474 s with the larger ones. The difference was small in one pass. The 8,192-token prompt alone
went from 30.528 s to 31.064 s. The `--prefill-chunk 8192` setting controls work per batch. A long
prompt runs in several batches and the generation limit is separate.

## Resuming a coding session

A prefix is the consecutive run of matching tokens from the start. Restoring it also requires a saved
engine state at or before the first difference. [The server](engine/src/dsv41/ds4_main.cpp) plans
these points inside a read where it can keep them without breaking the batch into smaller reads.

- **Stable instructions.** `DS4_LOCAL_CONTEXT_MARK=128803` identifies the first user boundary in
  this tokenizer. With the default settings a text read can keep the system prompt and tools if
  the boundary falls between 1,024 and 16,384 tokens and at least 32 tokens follow it.
- **Small edits.** With at least 1,024 new text tokens in an eligible read, the engine also tries
  to save a point 16 tokens before the end. On a short tool result the last token can overwrite the
  checkpoint from the start of the read. In a single session with no other point planned, the engine
  keeps that start in a separate slot. This matters when an editor cancels a second time during retry.
- **Pictures.** The [prefix check](engine/src/dsv41/ds4_marks.hpp) compares each picture's position
  and a hash of its dimensions and pixels in both directions. An addition, removal, replacement or
  partial match ends reuse at the start of the affected picture. The conversation keeps its starting
  point. With at least 512 new tokens the engine can also keep a point near the end, after the last
  image. A restart clears the in-memory points.

| Prompt | Without automatic points | With automatic points | Reused | Read |
| --- | ---: | ---: | ---: | ---: |
| 8,192 new tokens | 31.064 s | 31.206 s | 0 | 8,192 |
| 8,236 tokens after an edit at the end | 29.645 s | 2.370 s | 8,176 | 60 |
| 3,339 tokens in another OpenCode session with the same instructions | 20.794 s | 1.623 s | 3,297 | 42 |

Each cell is one prefill measurement. The last row used the same running server. Moving a changing
timestamp or tool result to the front of a long prompt can lose that advantage.

In a [separate interruption test](docs/LESSONS.md#resuming-an-interrupted-turn) at 125 W and
1,800 MHz per card, 179,781 of 179,824 tokens matched. The latest valid point was at 179,350.
That left **474 tokens to read**, even though only 43 differed. With six pictures in OpenCode the final
retry read 42 of 2,469 tokens in 1.940 s. Replacing a picture with another of the same size in an
independent check made the server read the replacement.

## Checking a change

Run the [restore-point test](engine/tests/dsv41/ds4_marks_test.cpp) from the project root.
It works without weights or a GPU and exits with status 0 on success.

```sh
mkdir -p build
c++ -std=c++20 -Iengine/src/dsv41 engine/tests/dsv41/ds4_marks_test.cpp -o build/ds4-marks-test
./build/ds4-marks-test
```

With a [running server](docs/INSTALL.md#connect-a-coding-tool), check the model first. Run one
request at a time and read the last completed request after each one. The commands print counts and
timings without prompt text.

```sh
base=http://127.0.0.1:8080
curl -fsS "$base/v1/models" | jq '.data[] | {id, limit}'
curl -fsS "$base/metrics" | jq '.requests[0] | select(. != null) |
  {finish, prompt_tokens, reused, prompt_ms, engine_generated, decode_ms, decode_tok_s}'
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw,temperature.gpu --format=csv
```

1. **Check the first decode.** In this checkout look for `duo verified 120 projections` and the
   per-card `stages` and `ring` counts in `terminal/.state/server.log`. Exclude the first check
   from steady-state rates.
2. **Compare like with like.** Keep the same weights, expert scores, clock limits, tool list, sampling
   settings and prompt order. Alternate the two configurations over several runs. Separate a fresh
   prompt, an edit at the end and a retry after cancellation. Check that changing an early token or
   a picture forces a read from a safe point. To isolate the row split in a test checkout, compare
   `DS4_LOCAL_DUO` values `"0"` and `"7"` in the [recipe](terminal/recipe/deepseek-1214.json).
   Restart between runs and record how many fixed experts fit each time. Both runs still use two GPUs.
3. **Count the work.** For completed requests divide new prompt tokens by prefill seconds. For decode,
   divide total engine-generated tokens by total decode seconds. Time the first visible answer in
   the client separately. Reasoning accounted for 95.2% of generated tokens on the five long jobs.
4. **Check the answer.** Run the same coding tests on both outputs. A bit-for-bit match on one CUDA
   projection tells us nothing about whether the generated program handles an empty input or a final
   partial record.

[Moving to a single Xeon E5-2680 v4](docs/XEON_E5_2680_V4.md) · [Install](docs/INSTALL.md)
