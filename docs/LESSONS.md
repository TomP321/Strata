# DeepSeek-V4.1-Flash-1214 on two 16 GiB RTX 4060 Ti cards

[Italiano](lang/LEZIONI.it.md) · [Run the tasks](../benchmarks/README.md) · [Measurements](../benchmarks/results.csv) · [Check by check](../benchmarks/checks.csv)

How long does it take to get working Python code through OpenCode? We tried ten tasks in Italian on
**OrcaRouter Mix-128G** with Strata and on the **DeepSeek API**. Strata generated 564,166
tokens at **20.75 tokens/s** during decode. The complete turns took 7 h 35 min 14 s.

| OpenCode | Checks | Tasks at 10/10 | Total time | Median time | Generated tokens | Reasoning |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Strata · Mix-128G | 76/100 | 7/10 | 7 h 35 min 14 s | 49 min 22 s | 564,166 | 551,958 |
| DeepSeek API | 100/100 | 10/10 | 20 min 35 s | 1 min 59 s | 288,646 | 278,094 |

## What passed

OpenCode 2.1.4 started in an empty project for each answer. We asked for one Python module and ran ten
groups of checks in separate processes. One point means that the entire group passed. Times run from
client startup to exit, including reasoning. Running the tests is timed separately. Each link opens the
full prompt. The case numbers match the files. The two security tasks ran first locally.

| Task | Strata /10 | DeepSeek /10 | Strata min:s | DeepSeek min:s | Strata tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| [01 · Django](../benchmarks/cases/01/prompt.txt) · Customer balances | 5 | 10 | 48:27 | 1:43 | 20.82 |
| [02 · Django](../benchmarks/cases/02/prompt.txt) · Stock reservations | 10 | 10 | 62:46 | 1:00 | 20.84 |
| [03 · FastAPI](../benchmarks/cases/03/prompt.txt) · Cursor pagination | 10 | 10 | 40:01 | 1:23 | 21.25 |
| [04 · FastAPI](../benchmarks/cases/04/prompt.txt) · Concurrent jobs | 10 | 10 | 37:49 | 2:23 | 21.05 |
| [05 · TensorFlow](../benchmarks/cases/05/prompt.txt) · Segment attention | 0 | 10 | 50:18 | 2:15 | 20.60 |
| [06 · TensorFlow](../benchmarks/cases/06/prompt.txt) · Masked Keras layer | 10 | 10 | 57:02 | 2:42 | 20.69 |
| [07 · PyTorch](../benchmarks/cases/07/prompt.txt) · Grouped-query attention | 1 | 10 | 57:16 | 2:48 | 20.71 |
| [08 · PyTorch](../benchmarks/cases/08/prompt.txt) · Cross-entropy in blocks | 10 | 10 | 50:55 | 4:24 | 20.50 |
| [09 · Security](../benchmarks/cases/09/prompt.txt) · Field permissions | 10 | 10 | 29:51 | 1:00 | 20.36 |
| [10 · Security](../benchmarks/cases/10/prompt.txt) · Incident detection | 10 | 10 | 20:48 | 0:58 | 20.50 |

Both answers passed 76 groups. The API also passed the other 24. All 20 responses ended
normally. One defect can affect several checks. We inspected the failed answers on separate copies
and kept the original results in the table.

- [01](../benchmarks/cases/01/test.py) · Strata · `test_half_open_window`, `test_cartesian_product`, `test_per_invoice_floor`, `test_order_and_latest_tie`, `test_batch_one_query`
- [05](../benchmarks/cases/05/test.py) · Strata · `test_unsorted`, `test_padding_and_empty_heads`, `test_nonfinite_masked`, `test_extreme_scores`, `test_zero_rows`, `test_zero_groups`, `test_one_graph`, `test_gradients`, `test_tied_maxima`, `test_many_segments`
- [07](../benchmarks/cases/07/test.py) · Strata · `test_grouped_heads`, `test_repeated_segment_ids`, `test_noncontiguous`, `test_masked_nonfinite`, `test_no_valid_query`, `test_empty_sequence`, `test_logits_and_ties`, `test_mqa_and_short_tail`, `test_bounded_blocks`

In [the balance report](../benchmarks/cases/01/test.py), the local answer aggregated before grouping by
customer or invoice, then took the first row. With payments of 30, 30 and 70 and refunds of 5 and 5,
it reported net cash of 25 and an outstanding balance of 975. The expected values were 120 and 880.
The hosted answer grouped the rows before applying the aggregate and returned both totals correctly.
The local answer did use one query. A query-count check alone would have missed the accounting error.

We also matched the 75 customers in the batch test by primary key. The local answer returned at least
one wrong field for 63 customers. The last invoice ID was correct for all 75. The hosted answer matched
every field. Here are the totals across those same rows.

| Report field | Expected | Strata | DeepSeek API | Wrong local rows |
| --- | ---: | ---: | ---: | ---: |
| Invoice count | 171 | 64 | 171 | 46 |
| Billed | 4,259 | 1,518 | 4,259 | 46 |
| Net cash | 205 | −70 | 205 | 62 |
| Outstanding | 7,258 | 1,920 | 7,258 | 59 |

In a separate copy of the local answer we added `values()` on the customer or invoice key before
`annotate()` in the seven aggregate subqueries. The same ten checks then passed. The original answer
scored **5/10**.

In [the stock reservation task](../benchmarks/cases/02/test.py), both answers passed all ten groups.
The local answer took a lock on the tenant before reading reservations, locked the stock rows in SKU
order and registered a notification with `transaction.on_commit`. For 48 items it used three SELECTs,
one UPDATE and one INSERT. SQLite let us observe the lock requests and the order of the queries.
This test cannot tell us how long a blocked writer would wait on PostgreSQL.

In [segment attention](../benchmarks/cases/05/test.py), all ten local checks stopped at the same line.
TensorFlow 2.21 raised `AttributeError` on `tf.log`. Changing that call to `tf.math.log` on a separate
copy let nine groups pass. For logits near ±10,000, computing the weights as `exp(score - log_z)` lost
precision in float32. The largest absolute error in the pooled values was 0.00050354. Dividing the
shifted exponentials by their segment sum fixed the last check. Both edits were made after scoring.
The first answer keeps its **0/10**. The API answer passed all ten groups on the first attempt.

For [packed attention](../benchmarks/cases/07/test.py), the local answer checked that `q`, `k` and `v`
each had three dimensions, then tried to unpack four. It rejected every valid input. The one point came
from the test for invalid arguments. In a separate copy, changing the three rank checks on that one
line from 3 to 4 let all ten groups pass. The original score is **1/10**.

The API listed `deepseek-flash` as DeepSeek-V4.1-Flash. The service did not identify a fixed 1214
revision. Each pair had the same request hash before replacing the hosted model name. We used **Max**
effort, one attempt, no tools and no repair turns. The [harness](../benchmarks/README.md#what-we-measured)
kept the same system date and output limits on both sides. The counts measure these attempts on these
checks. They cannot separate the effects of quantization, checkpoint editing and serving differences.

## Lessons

### 1. Measure the wait for code

97.8% of the tokens Strata generated were reasoning tokens. The code often started many
minutes after the first reasoning token. Both times below start at the relay. Prefill is the time the engine reports for reading
the prompt. The API does not expose equivalent engine timings.

| Case | Prompt | Reused | Prefill (s) | First token (s) | Answer starts (s) | Generated | Reasoning |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01 | 942 | 0 | 10.332 | 10.34 | 2,864.88 | 60,289 | 59,213 |
| 02 | 1,079 | 0 | 10.864 | 10.88 | 3,742.14 | 78,245 | 77,629 |
| 03 | 1,018 | 0 | 11.001 | 11.01 | 2,356.47 | 50,768 | 49,577 |
| 04 | 1,000 | 0 | 10.432 | 10.45 | 2,222.10 | 47,519 | 46,257 |
| 05 | 893 | 0 | 10.678 | 10.69 | 2,985.45 | 61,925 | 61,075 |
| 06 | 946 | 0 | 10.567 | 10.58 | 3,376.99 | 70,553 | 69,384 |
| 07 | 962 | 0 | 10.982 | 10.99 | 3,384.82 | 70,901 | 69,546 |
| 08 | 995 | 0 | 11.041 | 11.05 | 2,968.08 | 62,398 | 60,177 |
| 09 | 1,029 | 0 | 10.621 | 10.64 | 1,733.20 | 36,228 | 34,658 |
| 10 | 1,007 | 0 | 10.498 | 10.51 | 1,212.61 | 25,340 | 24,442 |

Strata read 9,871 new tokens in 107.015 seconds, or **92.24 tokens/s**.
Decode took 27,194.918 seconds for 564,166 engine tokens. Divide total tokens by
total time in each phase. A fresh 4,096-token prompt in a separate test took 17.328 seconds to read
(236.38 tokens/s). Prompt length and reuse matter. The largest local turn here used 79,324 tokens of
the 1,048,576-token context. This run measures short prompts followed by long answers.

### 2. Count the draft tokens the model kept

DSpark proposed 449,690 tokens. The main model accepted 258,993
(57.6%). The verifier still runs the six routed experts per layer. The [short tuning
runs](../OPTMIZATION.md) include the original engine with drafting off and on. They used shorter prompts
and answers and a different set of tasks.

### 3. Check both cards during generation

We sampled the Threadripper 1920X machine every two seconds during the local runs. CUDA 0 held
layers 0–19, vision and DSpark. CUDA 1 held layers 20–39 and the Q6_K output head. At startup the two
cards held 894 and 1,084 resident experts including 24 for DSpark. The [profile](DEEPSEEK41.md)
decides which weights start in VRAM. The router selects experts for each token.

| During decode | CUDA 0 | CUDA 1 |
| --- | ---: | ---: |
| Mean memory in use (MiB) | 15,682 | 15,656 |
| Mean GPU utilization | 59.8% | 50.2% |
| Mean board power (W) | 63.8 | 70.5 |
| Highest temperature (°C) | 52 | 58 |

Across 13,274 samples, CPU use averaged 58.4%. At least 17.28 GiB
of RAM stayed available. NVMe reads and writes averaged 2.95 and 0.01 MB/s.
These readings include other work on the machine. The CPU and GPU stages can overlap. Their utilization
figures alone do not measure how much faster a token could be generated.

### 4. Keep a stable prefix

#### Resuming an interrupted turn

We [closed a stream](../terminal/tools/check_resume.py) after eight text chunks and changed the last
instruction. With the same picture Strata reused **1,510 of 1,526 tokens** and read the last
16 in 613.9 ms. We then changed the picture from red to blue. The answer changed
with it. Strata read all 1,526 tokens again in 10.141 seconds. A matching prefix includes
image content and position. A restart clears the checkpoints. This small HTTP test is separate from the ten OpenCode runs.

[Install](INSTALL.md) · [What we tuned](../OPTMIZATION.md) · [Moving to the Xeon](XEON_E5_2680_V4.md)
