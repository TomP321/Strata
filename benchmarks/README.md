# Ten Python tasks with OpenCode

[Results and timings](../docs/LESSONS.md) · [Le prove in italiano](../docs/lang/PROVE.it.md) · [Runs](results.csv) · [Checks](checks.csv)

We gave the same ten programming problems to **OrcaRouter Mix-128G on Strata** and **DeepSeek-V4.1-Flash**
on the DeepSeek API. Each run starts OpenCode in an empty project and asks for one Python 3.12 module.
The prompts are in Italian. Each answer gets one attempt and ten groups of checks. We kept the first answer,
including any mistakes. A group earns one point if it passes in full.

| Case | What the program has to do | Checks |
| --- | --- | --- |
| [01 · Django](cases/01/prompt.txt) | Report customer balances in one query without counting payments twice | [ORM](cases/01/test.py) |
| [02 · Django](cases/02/prompt.txt) | Reserve stock once, handle a rollback and notify after commit | [Transactions](cases/02/test.py) |
| [03 · FastAPI](cases/03/prompt.txt) | Page through a tenant's event stream and close the iterator early | [Pagination](cases/03/test.py) |
| [04 · FastAPI](cases/04/prompt.txt) | Share a running job across clients, handle cancellation and expire results | [Concurrency](cases/04/test.py) |
| [05 · TensorFlow](cases/05/prompt.txt) | Pool unsorted segments with a mask per head and stable gradients | [Segment attention](cases/05/test.py) |
| [06 · TensorFlow](cases/06/prompt.txt) | Merge masked moments across batches and restore a Keras layer | [State and gradients](cases/06/test.py) |
| [07 · PyTorch](cases/07/prompt.txt) | Compute local grouped-query attention on packed sequences | [Windows and gradients](cases/07/test.py) |
| [08 · PyTorch](cases/08/prompt.txt) | Differentiate a weighted cross-entropy loss in vocabulary blocks | [Forward and backward](cases/08/test.py) |
| [09 · Security](cases/09/prompt.txt) | Compile field permissions with inheritance and tenant isolation | [Access control](cases/09/test.py) |
| [10 · Security](cases/10/prompt.txt) | Correlate out-of-order events in a synthetic access log | [Incident detection](cases/10/test.py) |

The two security tasks use synthetic data and the Python standard library. The Django tests run on SQLite.
They check query counts, transactions and lock requests. SQLite cannot reproduce the behavior of competing
row locks on PostgreSQL. The ML tests run on the CPU. Numerical checks use small dense references. Checks
on larger inputs catch common ways to allocate a full matrix. They cannot prove an asymptotic memory bound.

## Check an answer

Run `python3 benchmarks/test_harness.py` from the checkout to check the published files. This compares
the recorded request hashes, checks each prompt and test file and recomputes the scores from the individual
checks. It needs only the Python standard library. It does not generate or run any answers.

Use a separate test environment. We used Linux x86-64, Python 3.12 from `/usr/bin`, Bubblewrap,
`prlimit` and the [packages listed here](requirements.txt). The ML packages are only needed for cases 05–08.
The server has its own environment.

```sh
cd benchmarks
sha256sum --check cases.sha256
venv="$HOME/.venvs/strata-bench"
/usr/bin/python3.12 -m venv "$venv"
py="$venv/bin/python"
"$py" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu
"$py" -m pip install -r requirements.txt
"$py" check.py 01 /path/to/soluzione.py
```

[check.py](check.py) copies the answer and the test module into a temporary directory. Each group runs in
a new process with that directory mounted read-only, no network and no CUDA device. It gets 30 seconds
of CPU time, 60 seconds of elapsed time and 8 GiB of address space. A failed assertion, import error or
timeout fails that group. Keep `metrics.json` next to `soluzione.py` for answers from [run.py](run.py).
The checker verifies the case and the answer hash and scores an interrupted generation as zero.
Use a disposable machine for untrusted code. Check your environment before
comparing scores. We checked each task with a reference implementation before sending it to the models.

## Run a case

Install Git, Node and the Linux OpenCode binary on your path. We used OpenCode 2.1.4.
[run.py](run.py) creates a disposable home and a Git project in a temporary directory. It leaves the
client's usual settings and history alone. A dry run sends the request to a local test endpoint
and prints its SHA-256 without calling either model.

```sh
"$py" run.py 01 --dry-run --reproduce
```

Start [Strata](../docs/INSTALL.md) and wait for the model to be idle. Give each run a new output directory
outside this checkout. Generation and evaluation are separate steps. Read the generated file before testing it.

```sh
out="$HOME/strata-answers"
"$py" run.py 01 --reproduce --out "$out/local/01"
"$py" check.py 01 "$out/local/01/soluzione.py"
```

The optional `--deepseek` flag sends one task to the **paid** DeepSeek API. It reads `DEEPSEEK_API_KEY` from
the calling process. Only the local relay uses that key. For a paired run, pass the SHA-256 printed by the
first command as `--expect` on the second. The relay checks it before forwarding the prompt.

```bash
read -rsp 'DeepSeek API key ' DEEPSEEK_API_KEY
echo
DEEPSEEK_API_KEY="$DEEPSEEK_API_KEY" "$py" run.py 02 --deepseek --reproduce --out "$out/api/02"
unset DEEPSEEK_API_KEY
expected=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["request_hash"])' "$out/api/02/metrics.json")
"$py" run.py 02 --reproduce --expect "$expected" --out "$out/local/02"
```

## What we measured

The harness calls `opencode run --standalone --format json --model llama-cpp/strata#max`.
The relay removes the CLI's outer quotes when present, drops tool definitions and sets `max_tokens` to
393,216 with reasoning enabled. It hashes the complete JSON request with sorted keys before changing
the hosted model name to `deepseek-flash`. Both sides have 1,048,576 tokens of context and use **Max** effort.
No client tools, follow-up prompts, repairs or retries contribute to a score. We remove a single outer
Markdown code fence if present. An unfinished answer earns zero.

The published run kept OpenCode 2.1.4's additional `max_completion_tokens=256000` field on both sides.
Strata gives this field precedence. The API does not report which field took precedence. Use
`--reproduce` to keep this field and use the recorded date in OpenCode's system message, December 27,
2026. Case 08 started after midnight UTC locally. The relay blocked the new date before contacting
Strata, restored the date in the paired request and verified the full request hash before sending it.
Omit the flag for a new run with today's date and just the model's 393,216-token output limit.
Always use the same setting on both sides.

The [results](results.csv) include a row per task and service. Each row of [checks.csv](checks.csv) names
a test function and records a pass (1) or failure (0) for each side. The wall time covers OpenCode startup through
exit. It excludes checking the answer. The first reasoning and answer times start when the relay sends the
request. Token totals include reasoning. The local prefill and decode rates use the engine's own token counts
and times. We leave engine counters blank when the service omits them. The file records hashes and counts.
Generated programs, reasoning text and client state stay out of the checkout.

We ran the comparison in December 2026 on a Threadripper 1920X with 128 GiB of RAM and two
16 GiB RTX 4060 Ti cards at stock settings. The measured build used the published weights, expert profile
and inference settings with additional counters for tuning. The local runs started with the two security
tasks, then Django, FastAPI, TensorFlow and PyTorch. The table follows the case numbers. Each turn had a
fresh client. The server stayed loaded between turns.

The API name covers a moving service. It does not identify a fixed 1214 checkpoint. A single sample per
task measures these particular answers. It cannot isolate the effect of quantization, editing the checkpoint
or differences in serving and sampling.

## Short engine measurements

[speed.csv](speed.csv) covers a separate [tuning run](../OPTMIZATION.md). We compared Strata v0.2.40
with drafting off and on and the Mix-128G recipe with drafting on. Each configuration used the same
ten short streaming requests and two prefill probes through the local HTTP API. The client closed each
decode stream at a target length. The engine can finish more tokens before it observes the close.
Use the measured counts in `decode_tokens`, summed over the rows with `phase=decode`, and divide by
the sum of `decode_ms` in seconds. The two prefill probes request a single token and leave the decode
columns blank. Only the ten complete OpenCode answers per service contribute to the Python scores.
