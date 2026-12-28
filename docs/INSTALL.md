# Install Strata on Linux

This build runs DeepSeek-V4.1-Flash-1214 Abliterated on two 16 GiB RTX 4060 Ti cards. If your model is already on
an NVMe drive, leave it there. Strata reads it in place.

These commands install one model, OrcaRouter's Mix-128G build. This release has no alternate recipe. Strata needs
seven files, six from OrcaRouter and one DSpark draft predictor from ISTA-DASLab. The [OrcaRouter notes](ORCAROUTER.md)
describe the build in detail.

## What you need

- Linux x86-64, an AVX2 CPU, 128 GiB of RAM and two NVIDIA RTX 4060 Ti 16 GiB cards visible as CUDA 0 and 1.
- An NVIDIA driver and CUDA Toolkit with `nvcc`, cuBLAS and the CUDA runtime. The development machine used CUDA 13.
  The build targets `sm_89`. Use a C++20 compiler supported by your CUDA Toolkit and CMake 3.24 or newer.
- Git, GNU patch, Python 3.10 or newer with venv and pip, Bash, a current curl (7.83.1 or later), jq, file and the usual Linux command line tools.
- 234,049,771,552 bytes (217.98 GiB) on an NVMe drive for the seven model files. Allow space for the build, Python,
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
  DeepSeek-V4.1-Flash-1214-abliterated-Mix-128G-00002-of-00005.gguf
  DeepSeek-V4.1-Flash-1214-abliterated-Mix-128G-00003-of-00005.gguf
  DeepSeek-V4.1-Flash-1214-abliterated-Mix-128G-00004-of-00005.gguf
  DeepSeek-V4.1-Flash-1214-abliterated-Mix-128G-00005-of-00005.gguf
  mmproj-DeepSeek-V4.1-Flash-1214-abliterated-BF16.gguf
  dspark/
    dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf
```

| Files | Source | Size |
| --- | --- | ---: |
| Five GGUF files and the BF16 projector | [OrcaRouter](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF) | 225,543,491,520 bytes · 210.05 GiB |
| DSpark MXFP4 draft predictor | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF#speculative-decoding) | 8,506,280,032 bytes · 7.92 GiB |
| All seven files | | 234,049,771,552 bytes · 217.98 GiB |

OrcaRouter keeps the five GGUF files under `Mix-128G/` on Hugging Face. Here they sit at the top of the folder, next
to the projector. The draft predictor goes in `dspark/`. The GiB figures are rounded from the byte counts.

The second GGUF file holds the IQ4_NL Engram table. The engine reads its rows for layers 1 and 14 from the NVMe drive
on demand. Vision uses OrcaRouter's matched BF16 projector on CUDA 0. The original Engram safetensors, the original
vision projector and a separate `--engram` file are never loaded. The DSpark file is a draft predictor for MTP.
The main model verifies its proposals and the server lists one model.

Use `export STRATA_MODEL_DIR=/path/to/deepseek41-orcarouter` if the folder is outside the checkout. Otherwise the
default is `models/deepseek41-orcarouter` under the checkout. The variable takes an absolute path that points directly
at the folder. [orcarouter-mix-128g.sha256](orcarouter-mix-128g.sha256) lists the SHA-256 digest of all seven files,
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
- `terminal/.venv/bin/python terminal/tools/strata_weights.py --verify` reads all 217.98 GiB. Run it once for an existing download.
- `terminal/strata check` checks sizes, the first GGUF, the tokenizer, the expert profile and the run config without loading the model.

To check files you placed by hand with `sha256sum`, run this from the checkout. It reads all seven files once.

```sh
weights="${STRATA_MODEL_DIR:-models/deepseek41-orcarouter}"
(cd "$weights" && sha256sum --check -) < docs/orcarouter-mix-128g.sha256
```

The expert profile is read-only. It covers Italian, Python, Django, FastAPI, Blender and meshes in STL, OBJ and glTF,
and it controls placement only.

## Upgrade from an earlier release

This release serves one model and reads one folder. None of these steps deletes a file.

- Update the checkout and run `./setup.sh` again so the engine and the Terminal match this release.
- Leave an older `models/deepseek41` folder where it is. Its GGUF files, Engram safetensors and projector are no longer read.
- Point `STRATA_MODEL_DIR` at the new folder wherever you set it, including your shell profile and the systemd unit.
  `cp -n` keeps a unit you installed earlier, so compare it with `terminal/strata-deepseek-1214.service` by hand.
- Stop a server from the earlier release before you start this one. Under systemd, use
  `systemctl --user stop strata-deepseek-1214`.
- Update the model ID in your coding tool. The server now lists `deepseek-v4.1-flash-1214-abliterated-mix-128g`.
- Keep the older files until `terminal/strata check` passes and a first chat works. If the drive cannot hold both
  sets, move the older folder to another drive first.

If you already keep the Mix-128G files in the layout used on Hugging Face, move the five GGUF files up next to the
projector. A move within one drive is a quick rename. Then add the draft predictor to `dspark/`.

```sh
cd /path/to/deepseek41-orcarouter
mv -n Mix-128G/*.gguf .
mkdir -p dspark
```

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
- **Little free VRAM.** Close other GPU applications. Check the two layer ranges and the number of resident
  experts in `terminal/.state/server.log`. Each card takes 20 of the 40 layers. The first card also holds the vision
  projector and the three DSpark blocks. A display can take memory on just one card.
- **Checking an engine build.** Run `ctest --test-dir engine/build --output-on-failure`. To check the downloader and HTTP library,
  run the following from the checkout after setup. These tests use a local mock server.

```sh
py="$PWD/terminal/.venv/bin/python"
"$py" -B terminal/tools/test_strata_weights.py
lib=$("$py" -B terminal/tools/strata_runtime.py)
(cd "$lib/terminal" && "$py" -B -m unittest serve.test_dsv41_1214 serve.test_context_overflow)
```

The host tests need no weights. To compare the packed Q6_K output head with the ordinary matvec, build
the optional CUDA test. It uses synthetic rows and runs on each visible card. Run it with the server stopped.

```sh
cmake -S engine -B engine/build -DSTRATA_BUILD_TESTS=ON -DSTRATA_BUILD_CUDA_TESTS=ON
cmake --build engine/build --target ds4_marks_test ds4_q10_test ds4_iq1_s_test ds4_q6_head_test
ctest --test-dir engine/build --output-on-failure
```

To check an interrupted turn with images, start the server and leave it idle. This test takes the session
and replaces its cached prompt. It closes the stream, edits the end of the same request and then changes
the picture. The first edit should reuse the prefix. The new picture must change the answer.

```sh
"$py" -B terminal/tools/check_resume.py
```

For the ten programming tasks, see [Testing Python answers with OpenCode](../benchmarks/README.md).
