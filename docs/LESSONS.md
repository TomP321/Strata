# DeepSeek-V4.1-Flash-1214 on two 16 GiB RTX 4060 Ti cards

[Italiano](lang/LEZIONI.it.md) · [Run config](../terminal/recipe/deepseek-1214.json)

The [hardware guide](hardware/README.md) shows where the weights go. The
[optimization guide](optimizations/README.md) follows the work from routing to verification.

## Reading a prompt

Check how many tokens Strata reused. Divide the number of new tokens by the time spent reading them.
For a follow-up that reuses 1,510 of 1,526 tokens, the prefill count is 16. The same conversation
can take longer after a restart because the prefix is gone.

## Generating a reply

For decode, divide the number of generated tokens by the time spent generating them. Keep the time
to the first token separate. At Max effort the model can spend much of a turn reasoning before it
begins the answer.

DSpark proposes tokens. The main model verifies them and keeps a prefix of each proposal. Count
how many it accepts and time the whole decode step, including the work on discarded proposals.

## Checking both cards

CUDA 0 holds layers 0–19, vision and DSpark. CUDA 1 holds layers 20–39 and the Q6_K output head.
The [profile](DEEPSEEK41.md) helps place the weights in VRAM. The router selects experts for each
token. CPU work on other experts can overlap with both cards. Read the CPU and GPU timings together.

## Resuming an interrupted turn

We [closed a stream](../terminal/tools/check_resume.py) after eight text chunks and changed the last
instruction. With the same picture Strata reused **1,510 of 1,526 tokens** and read the last
16 in 858.9 ms. We then changed the picture from red to blue. The answer changed
with it. Strata read all 1,526 tokens again in 10.998 seconds. We ran this check on the [development machine](hardware/README.md)
with reasoning off for these requests. A matching prefix includes image content and position. A restart clears the checkpoints.

[Install](INSTALL.md) · [What we tuned](optimizations/README.md) · [Moving to the Xeon](XEON_E5_2680_V4.md)
