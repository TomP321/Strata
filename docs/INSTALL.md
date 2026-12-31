# Install Strata on Linux

Check the [hardware we used](hardware/README.md) for DeepSeek-V4.1-Flash-1214 Abliterated.
If your model is already on an NVMe drive, leave it there. Strata reads it in place.

The [nine files](ORCAROUTER.md) belong to one model. Four OrcaRouter Mix-128G parts carry the backbone.
The downloader collects the selected Mix-256G matrices in one small GGUF. The remaining files hold two
MXFP8 Engram tables, the Abliterated BF16 projector and the DSpark predictor.

## What you need

- Linux x86-64, an AVX2 CPU, 128 GiB of RAM and two NVIDIA RTX 4060 Ti 16 GiB cards visible as CUDA 0 and 1.
- An NVIDIA driver and CUDA Toolkit with `nvcc`, cuBLAS and the CUDA runtime. The development machine used CUDA 13.
  The default build includes native code for `sm_89` and PTX for Ampere or newer cards.
  Use a C++20 compiler supported by your CUDA Toolkit and CMake 3.24 or newer.
  Setup uses `CUDACXX` when set, then `/usr/local/cuda/bin/nvcc`, then the first `nvcc` on `PATH`.
  When more than one toolkit is installed, CMake looks for the runtime and cuBLAS beside the selected
  compiler. Check `CMAKE_CUDA_COMPILER`, `CUDA_cudart_LIBRARY` and `CUDA_cublas_LIBRARY` in
  `engine/build/CMakeCache.txt` before rebuilding with a different toolkit.
- Git, GNU patch, the OpenSSL development headers and libcrypto, Python 3.10 or newer with venv and pip, Bash, a current curl (7.83.1 or later), jq, file and the usual Linux command line tools.
- 333,920,631,368 bytes (310.99 GiB) on an NVMe drive for the nine model files. Allow space for the build, Python,
  the file cache and logs as well.
- For a first download, request access to OrcaRouter's files on the
  [model card](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF).

## Install from a source checkout

Follow [Install](../README.md#install). Run `./setup.sh` from the checkout. It makes `terminal/.venv`, installs the
[pinned Python packages](../terminal/requirements.txt) and builds `engine/build/strata-dsv41`.
It installs the shared Strata HTTP code and web chat at a [fixed revision](../terminal/tools/strata_runtime.py).
The local DeepSeek adapter and [server changes](../terminal/serve/deepseek41.patch) apply to that revision.
A start makes no package or model downloads.

To read the shared files from a local Strata Git checkout with that commit, use
`./setup.sh --source /path/to/Strata`. Setup reads the commit, so local edits in that checkout stay private.

## Put the files together

```text
deepseek41-orcarouter/
  DeepSeek-V4.1-Flash-1214-abliterated-Mix-128G-00001-of-00005.gguf
  DeepSeek-V4.1-Flash-1214-abliterated-Mix-128G-00003-of-00005.gguf
  DeepSeek-V4.1-Flash-1214-abliterated-Mix-128G-00004-of-00005.gguf
  DeepSeek-V4.1-Flash-1214-abliterated-Mix-128G-00005-of-00005.gguf
  mmproj-DeepSeek-V4.1-Flash-1214-abliterated-BF16.gguf
  engram-1214-mxfp8/
    model-00047-of-00048.safetensors
    model-00048-of-00048.safetensors
  experts-256g/
    4c299c782fa590a1f6594f7f788bb69e87e136e602fdc69b02334b6672f45664.gguf
  dspark/
    dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf
```

| Files | Source | Size |
| --- | --- | ---: |
| Four GGUF files and the BF16 projector | [OrcaRouter](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF) | 114,948,200,928 bytes · 107.05 GiB |
| Selected Mix-256G experts | [Matrix offsets](../terminal/recipe/experts-256g.csv) | 7,393,072,832 bytes · 6.89 GiB |
| Layers 1 and 14, MXFP8 | [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | 203,073,077,576 bytes · 189.13 GiB |
| DSpark MXFP4 draft predictor | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF#speculative-decoding) | 8,506,280,032 bytes · 7.92 GiB |
| All nine files | | 333,920,631,368 bytes · 310.99 GiB |

Part 2 of Mix-128G holds the IQ4_NL Engram tables. Skip it. The Terminal passes `--engram` for the two original
DeepSeek files. The engine reads the rows it needs on demand. Keep the matched BF16 projector for the
Abliterated model. Vision runs on CUDA 0. DSpark proposes tokens for the main model to verify.

The downloader reads 1,314 byte ranges from Mix-256G. It checks each matrix and the complete expert file.
A partial file resumes at the first missing or damaged matrix. The five large donor shards can stay on Hugging Face.

Use `export STRATA_MODEL_DIR=/path/to/deepseek41-orcarouter` if the folder is outside the checkout. Otherwise the
default is `models/deepseek41-orcarouter` under the checkout. The variable takes an absolute path that points directly
at the folder. [orcarouter-mix-128g.sha256](orcarouter-mix-128g.sha256) lists the SHA-256 digest of all nine files,
with paths relative to the folder.

After access is approved, use a [read token](https://huggingface.co/settings/tokens) for the account
that has access to the model. In Bash, enter the token at the prompt. Download and verification run
separately from inference. An existing set of files can be checked and served offline.

```bash
read -rsp "Hugging Face read token " HF_TOKEN && echo
HF_TOKEN="$HF_TOKEN" terminal/.venv/bin/python terminal/tools/strata_weights.py --download
unset HF_TOKEN
```

- `terminal/.venv/bin/python terminal/tools/strata_weights.py --download` resumes partial files and verifies every digest.
- `terminal/.venv/bin/python terminal/tools/strata_weights.py --verify` reads all 310.99 GiB. Run it once for an existing download.
- `terminal/strata check` checks sizes, the first GGUF, the tokenizer, the expert profile and the run config without loading the model.

To check files you placed by hand with `sha256sum`, run this from the checkout. It reads all nine files once.

```sh
weights="${STRATA_MODEL_DIR:-models/deepseek41-orcarouter}"
(cd "$weights" && sha256sum --check -) < docs/orcarouter-mix-128g.sha256
```

The expert profile is read-only. It covers Italian, Python, Django, FastAPI, Blender and meshes in STL, OBJ and glTF,
and it controls placement only.

## Upgrade from an earlier release

This release serves one model and reads one folder. None of these steps deletes a file.

- Update the checkout and run `./setup.sh` again so the engine and the Terminal match this release.
- Keep parts 1, 3, 4 and 5, the projector and DSpark when you already have the pinned files.
  Compare their names and digests with the [file list](orcarouter-mix-128g.sha256). The downloader
  checks files already in place. Allow space for the missing files, including both original Engram
  tables and the 6.89 GiB expert file if needed.
- Point `STRATA_MODEL_DIR` at the new folder wherever you set it, including your shell profile and the systemd unit.
  `cp -n` keeps a unit you installed earlier, so compare it with `terminal/strata-deepseek-1214.service` by hand.
- Stop a server from the earlier release before you start this one. Under systemd, use
  `systemctl --user stop strata-deepseek-1214`.
- Update the model ID in your coding tool. The server now lists `deepseek-v4.1-flash-1214-abliterated-mix-128g`.
- Keep the older files until `terminal/strata check` passes and a first chat works. If the drive cannot hold both
  sets, move the older folder to another drive first.

After a successful start, look for `engram=MXFP8_SF` and `40 shared, 398 routed` in the engine log.
Only after the checks pass, remove any superseded expert file and the unused part 2 from this model
folder if no other service needs them. Keep all nine files in the manifest under their original names.

## Start with strata-chat

For a foreground server, use `terminal/strata serve`, then `terminal/strata-chat` in another terminal. The chat
accepts `/immagine path/to/photo.png`, `/aiuto` and `/esci`. Run `terminal/strata-chat --web` to open the browser.

For on-demand startup on a systemd machine, put the checkout in `~/Strata` and run the following
from that folder. Skip this step if you already have a service listening on port 8080.

```sh
mkdir -p ~/.config/systemd/user
cp -n terminal/strata-deepseek-1214.service ~/.config/systemd/user/
systemctl --user daemon-reload
export PATH="$PWD/terminal:$PATH"
strata-chat
```

If the model directory is elsewhere, set `Environment="STRATA_MODEL_DIR=/absolute/path/to/deepseek41-orcarouter"` in the
unit under `[Service]` before reloading systemd. The unit runs in the user session. Shell exports are separate.
Keep `terminal/` on your PATH to use `strata-chat` from any directory. Exiting chat leaves the server running.
Use `systemctl --user stop strata-deepseek-1214` to free its memory.

## Run one session on two machines

`terminal/strata serve` is the usual two-card server. Combined inference uses two such machines
for one request. Install the same Strata revision and nine model files on both. Build on each
machine with `./setup.sh`. Both need two free CUDA cards when the model starts.

The tested pair has two 16 GiB RTX 4060 Ti cards and 128 GiB of RAM per host on wired gigabit
Ethernet. The first stage uses a Xeon E5-2680 v4 and the server a Threadripper 1920X.
The loader uses the cards visible to CUDA on each host. Other capacities, GPU architectures
and network speeds can change how much fits and how long the client waits.

Choose the server where your client connects. From there, make sure `ssh user@first` reaches
the other machine with a verified host key and can log in without a prompt. The remote command
uses the same absolute checkout path by default. Give `--first-root /path/to/Strata` if it differs.
Quote paths containing spaces. Set any custom model directory for non-interactive SSH sessions too.
Keep shell startup messages off standard output. The first command checks the two installations
without loading the model or stopping a service. It compares the engine protocol, model manifest,
tokenizer hashes, expert profile and recipes. Like `terminal/strata check`, it checks file sizes
and hashes the first shard. Use the full file check above after moving weights.

```sh
terminal/strata combined --first-stage user@first --check
terminal/strata combined --first-stage user@first
```

Keep the terminal open. Connect to the usual `http://127.0.0.1:8080/v1` on the server.
The [first stage](optimizations/README.md#one-session-on-four-cards) runs over SSH for the
life of the server. It loads its own weights. Prompt tokens, image embeddings, Engram rows
and intermediate activations travel between the two machines. Use two hosts you trust.
If the link fails, start a new session. The server cannot resume from half of a KV cache.

**Already running Strata as a system service?** If the same unit serves the local API on both
hosts, you can have Strata check both queues, pause the units and start them again when you exit.
This option needs `curl`, `nvidia-smi` and permission to run `sudo -n systemctl stop` and
`sudo -n systemctl start` for that unit on both hosts. Close clients that might submit new work.
Switching clears in-memory sessions.

```sh
terminal/strata combined --first-stage user@first --pause-service strata-server.service
```

Use **Ctrl+C** to return to the separate servers. Each host waits for its GPUs and restarts its
own service. Allow time to reload both models. Check that `/health` reports `loaded` before
sending another request.

The terminal keeps a pipe open to the process handling the switch. Closing the terminal closes
that pipe. A second SSH connection keeps the remote service paused. If it closes or goes silent
for 90 seconds, the first stage exits even when its data connection is still open. This ends the
conversation. The service and the first stage use a local Linux socket that leaves no file.
After a power loss, a forced kill or a lost SSH connection during the switch, check
`systemctl is-active strata-server.service` on each host and start any stopped unit.
Without `--pause-service`, combined inference leaves system services alone.

### Keep the combined server running

Use the [user service](../terminal/strata-combined@.service) on the server only.
Both machines need a running systemd user manager. For operation without a login, enable
lingering for the service user on each host. Set up an SSH alias such as `first` for the
other machine. Check `terminal/strata combined --first-stage first --check` before switching.
Stop other servers on those GPUs and prevent them from starting at boot, including any units
that a gateway starts. The example uses `~/Strata` on both machines. Adjust the two paths
in the unit and add `--first-root` for a different remote checkout.

```sh
mkdir -p ~/.config/systemd/user
cp -n terminal/strata-combined@.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now strata-combined@first.service
```

`--systemd` runs the worker in a transient `strata-stage.service` on the first host.
The server passes the SSH streams to that unit and keeps a separate connection for liveness.
Only the server listens on port 8080. Check `/health` for `loaded` before sending work.
If either machine restarts, the server retries until the other host and its GPUs are available.
This starts a new session. To go back to separate servers, run
`systemctl --user disable --now strata-combined@first.service` on the server, wait for the
worker to exit and re-enable the original units. `--systemd` never switches them for you.

## Connect a coding tool

Use the OpenAI-compatible base URL `http://127.0.0.1:8080/v1` and the ID returned by the server.

```sh
curl -fsS http://127.0.0.1:8080/v1/models | jq '.data[] | {id, limit, architecture}'
```

You should see `deepseek-v4.1-flash-1214-abliterated-mix-128g`, `limit.context` of 1,048,576, `limit.output` of 393,216
and both text and image input. It is the only entry. The DSpark predictor drafts inside the server and is never listed.
Reasoning starts at Max and shares the output limit with the answer, within the space left by the prompt.
Clients can request a smaller output or set reasoning effort per request.
The server listens on loopback. Setup leaves your OpenCode configuration alone.

## Troubleshooting

- **No CUDA compiler.** Set `CUDACXX` to the full path of `nvcc` before setup. Check that `nvidia-smi -L` sees both cards.
- **Missing shard.** Set `STRATA_MODEL_DIR` to the directory that holds the first GGUF. Check the names above.
  The draft predictor goes one level deeper, in `dspark/`. Verify the files before replacing one.
- **An old server answers.** Check `/v1/models` and the service name before starting another copy. The chat checks
  the served family and model ID before sending a message.
- **Little free VRAM.** Close other GPU applications. Check the layer ranges and the number of resident
  experts in `terminal/.state/server.log` or `terminal/.state/combined.log`. Each card takes 20 of the
  40 layers on one machine and 10 when using two. The server also holds the vision projector and
  the three DSpark blocks. A display can take memory on just one card.
- **Checking an engine build.** Run `ctest --test-dir engine/build --output-on-failure`. To check the downloader,
  combined mode and the HTTP library, run the following from the checkout after setup. The tests need
  no second host and leave system services alone.

```sh
py="$PWD/terminal/.venv/bin/python"
"$py" -B terminal/tools/test_strata_weights.py
"$py" -B terminal/tools/test_strata_pair.py
"$py" -B terminal/tools/strata_experts.py --check
lib=$("$py" -B terminal/tools/strata_runtime.py)
(cd "$lib/terminal" && "$py" -B -m unittest serve.test_dsv41_1214 serve.test_context_overflow)
```

The host tests need no weights. They check the first-stage protocol, the prefill ring across different
batch boundaries, the copies from RAM and the packed CPU kernels. The optional CUDA tests check
attention, quantized matrix products, the output head and prefill on synthetic inputs. Stop the
server before running them.

```sh
cmake -S engine -B engine/build -DSTRATA_BUILD_TESTS=ON -DSTRATA_BUILD_CUDA_TESTS=ON
cmake --build engine/build --target ds4_marks_test ds4_flow_test ds4_q10_test ds4_iq1_s_test \
    ds4_q6_head_test ds4_prefill_test ds4_stage_test ds4_iq1_s_pack_test ds4_attention_test \
    ds4_k_rows_test ds4_iq1_light_test
ctest --test-dir engine/build --output-on-failure
```

To check an interrupted turn with images, start the server and leave it idle. This test takes the session
and replaces its cached prompt. It closes the stream, edits the end of the same request and then changes
the picture. The first edit should reuse the prefix. The new picture must change the answer.

```sh
"$py" -B terminal/tools/check_resume.py
```

See [Resuming an interrupted turn](LESSONS.md#resuming-an-interrupted-turn) for the token counts.
