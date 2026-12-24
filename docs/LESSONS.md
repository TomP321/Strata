# DeepSeek-V4.1-Flash-1214 on two 16 GiB RTX 4060 Ti cards

We ran five coding tasks through OpenCode. The server averaged **18.96 tokens/s** during decode.
The biggest change to the wait for an edited prompt came from reusing the part that stayed the same.
[Italiano](lang/LEZIONI.it.md) · [How the model is set up](DEEPSEEK41.md)

We measured the deployed build on the Threadripper. We built and checked the published code without repeating
the generations. The prefix comparison below uses one run per setting. The interruption test in section 6
was a separate run with lower power and clock limits.

## Setup

| Item | Value |
| --- | --- |
| Machine | Linux x86_64, Threadripper 1920X with 12 cores, 24 threads and 2 NUMA nodes, 128 GiB RAM, local 512 GB NVMe |
| GPUs | 2 × RTX 4060 Ti 16 GiB at stock settings, each on PCIe Gen3 x8 |
| Model | DeepSeek-V4.1-Flash-1214, GSQ-RCO IQ2_XXS, five GGUF shards |
| Engram | Original MXFP8 safetensors, layers 1 and 14 |
| Vision | BF16, resident on CUDA 0 |
| DSpark/MTP | Disabled |
| Context capacity | 1,048,576 tokens allocated |
| Output cap | 393,216 tokens including reasoning, subject to remaining context |
| Effort | max |
| Server | Port 8080 on loopback |
| Layers | 40 serial layers, 0 to 19 on GPU 0, 20 to 39 and the head on GPU 1 |
| Experts | 384 routed per layer, 6 selected per token plus shared |
| Expert placement | 715 and 734 fixed experts in VRAM across the two GPUs, up to 28 recent per layer |

## Lessons

### 1. A small set of experts in VRAM served most lookups

Of 15,360 routed experts, 715 stayed on the first card and 734 on the second. The engine copied 12,934 of the
remaining 13,911 experts into RAM and read 977 in place from the files. Each layer can also keep up to 28 recently
used experts in VRAM. During decode on the first task in section 7, 76.62% of expert lookups hit VRAM. [How the
cache works](DEEPSEEK41.md#which-experts-stay-in-memory).

Check the hit rate on the work you do most often before deciding how much VRAM to give to experts.

### 2. Using idle GPU time can cost VRAM for experts

The layers run serially, so each GPU waits while the other works. Decode puts part of that wait to use. It splits
the eligible Q_B, O_A and O_B projections, stored as Q5_K, by whole rows 75/25 across both GPUs. Average GPU load
during decode was about 57 to 58% on each card, with no swapping.

Less idle time can cost VRAM that would otherwise hold experts. These notes include no run without the split, so
compare both on your own machine before adopting it.

### 3. Split on whole rows and check the result at runtime

With whole rows, each output value is computed entirely on one device. The first check at runtime compared the
split output bit for bit with a reference for 120 projections, 1,843,200 FP32 values in all. All 1,843,200 values
matched. The check covers only those projections on this build and hardware. If you split work across devices, keep
such a check in the runtime and state its exact scope.

### 4. Routing is computed early

The CPU side of the engine uses AVX2. Routing is computed early, so the engine knows which experts a token needs
before it uses them. In the first task 23.38% of lookups missed VRAM, and those are the cases where advance notice
can help. These notes include no separate measurement of its effect.

### 5. Prefill staging and device slots are separate settings

Prefill sends many tokens through a layer at once and touches far more experts than a decode step. The deployed
build uses host staging of 32 per device against 16 device slots. Host staging uses RAM and device slots use VRAM,
and this machine has 128 GiB of the first and 16 GiB per card of the second.

### 6. Prefix checkpoints reward stable prompts

The server takes prefix checkpoints automatically and reuses one only when the full prefix matches.
These three measurements used text prompts.

| Case | Prompt tokens | Reused tokens | Prefill without checkpoints (s) | Prefill with checkpoints (s) |
| --- | --- | --- | --- | --- |
| Cold prompt | 8,192 | none | 31.064 | 31.206 |
| Edited prompt | 8,236 | 8,176 | 29.645 | 2.370 |
| New OpenCode session, same long system prefix | 3,339 | 3,297 | 20.794 | 1.623 |

In the session case the full client time fell from 23.749 s to 4.616 s. The cold prompt took about the same time
with checkpoints enabled. The 60 and 42 tokens that were not reused still took 2.370 s and 1.623 s, so a short tail
has a cost of its own. A change early in the prompt forced a full recompute, so keep stable text such as a long
system prompt at the front and put what changes at the end.

The first two rows are standalone measurements and the third was taken through OpenCode. Each time is a single
measurement and none is a speed guarantee.

#### Resuming an interrupted turn

The last token of a prompt replaces the checkpoint that kept the start of the read. A short tool result can
leave no other checkpoint close by. When a single text session has no other points planned, the engine keeps
the start in its existing set of restore points. This saves the same state without splitting the read.

We ran one isolated OpenCode session at max effort with synthetic Python code. Each GPU was limited to 125 W
and 1,800 MHz. We interrupted the answer after 426 tokens, asked OpenCode to continue, then interrupted it
again during prefill. Each time we sent three interrupt requests. Only the first found a running turn.

| Turn | Prompt tokens | Reused | Read | Prefill (s) |
| --- | ---: | ---: | ---: | ---: |
| Python source after a short file check | 178,247 | 1,433 | 176,814 | 483.292 |
| Tool result, interrupted during decode | 179,350 | 178,327 | 1,023 | 14.086 |
| First retry, interrupted during prefill | 179,784 | 179,350 | 434 | 11.912 |
| Ask for the function name | 179,824 | 179,350 | 474 | 12.426 |

On the last turn 179,781 tokens matched. The latest saved point within that prefix was at 179,350.
The model returned the correct function name. This run checks recovery. The prompts differ between rows,
so the times do not measure a speedup.

#### Resuming with pictures

Two pictures can have the same number of image tokens and different pixels. The server checks each
picture's position and the hash of its size and pixels before reusing a point. Adding, removing or changing
a picture rules out points past the start of that picture. The points stay with the conversation in memory.

We sent 59 synthetic pictures through the chat API. The next turn added 1,014 tokens. We closed the stream
during prefill and changed the last three tokens. Of the 2,292 tokens on retry, Strata reused 2,274 and read
18 in 1.411 s. After another interruption during decode it read 19 in 0.985 s. Neither retry read the pictures
again. In a separate check, replacing a picture with another of the same size left the token IDs unchanged.
The server read the new picture.

We also ran OpenCode with six synthetic pictures, sending three interrupts during decode and three during
the next prefill. The final prompt reused 2,427 of 2,469 tokens and read the other 42 in 1.940 s.

### 7. Report rates with the counts behind them

Five independent single-turn code generation tasks completed out of ten planned. Each ran once through an isolated
OpenCode client at max effort, without tools and without cache hits.

| Task | Input tokens | Prefill (s) | Generated tokens | Decode (s) | Client elapsed (s) |
| --- | --- | --- | --- | --- | --- |
| Python route with a coupon | 719 | 13.9019 | 17,798 | 949.2005 | 964.111 |
| JavaScript promise cache | 756 | 14.5003 | 28,191 | 1,486.7682 | 1,503.091 |
| SQLite uptime | 709 | 13.8756 | 9,293 | 496.9236 | 512.287 |
| Python streaming CSV reader | 756 | 13.8265 | 15,116 | 781.2124 | 796.192 |
| JavaScript exact capped allocation | 719 | 14.1283 | 12,108 | 637.7961 | 653.300 |
| Total | 3,659 | 70.2326 | 82,506 | 4,351.9008 | 4,428.981 |

Generated tokens include reasoning. Client elapsed time was 1.0 to 1.8 s longer than prefill plus decode in each
task. Total tokens divided by total seconds gives 52.10 tok/s for prefill and 18.96 tok/s for decode. Per-task
decode rates ranged from 18.70 to 19.35 tok/s.

- 95.2% of generated tokens were reasoning, so time to first generated token says little about time to first
  visible code. Report the two separately. This table contains neither.
- Prefill rate varied widely with prompt length in these measurements. The five OpenCode prompts of 709 to 756
  tokens came to 52.10 tok/s, while the standalone cold prompt of 8,192 tokens in lesson 6 took 31.064 s, about 264
  tok/s. Quote prefill as seconds for a stated prompt length.
- The 1,048,576 token context is an allocated capacity. Even the separate interruption test in section 6
  reached only 179,824 input tokens. The longest generation in the five tasks was 28,191 tokens.

### 8. What passed the checks

On these five tasks the local build and a hosted provider each passed 49 of 50 fixed check groups. Five tasks are
too few to compare the two. Additional edge cases still exposed problems in the generated code, for example an
SQLite integer overflow and a CSV reader holding the previous row. A fixed set of checks speaks only for the cases
it lists. We make no general accuracy claim.

Corrections and measurements from other machines are very welcome.
