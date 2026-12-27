# Install Strata on Linux

This build runs DeepSeek-V4.1-Flash-1214 on two 16 GiB RTX 4060 Ti cards. If your model is already on an NVMe
drive, leave it there. Strata reads it in place.

These commands install the GSQ-RCO IQ2_XXS recipe. If you have the abliterated GGUF files, read the
[OrcaRouter notes](ORCAROUTER.md) before downloading any Engram files.

## What you need

- Linux x86-64, an AVX2 CPU, 128 GiB of RAM and two NVIDIA RTX 4060 Ti 16 GiB cards visible as CUDA 0 and 1.
- An NVIDIA driver and CUDA Toolkit with `nvcc`, cuBLAS and the CUDA runtime. The development machine used CUDA 13.
  The build targets `sm_89`. Use a C++20 compiler supported by your CUDA Toolkit and CMake 3.24 or newer.
- Git, GNU patch, Python 3.10 or newer with venv and pip, Bash, curl, jq, file and the usual Linux command line tools.
- 342,850,974,703 bytes for the eight model files. Allow space for the build, Python, the file cache and logs as well.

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
deepseek41/
  DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf
  DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00002-of-00005.gguf
  DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00005.gguf
  DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00004-of-00005.gguf
  DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00005-of-00005.gguf
  mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf
  engram/
    model-00047-of-00048.safetensors
    model-00048-of-00048.safetensors
```

Use `export STRATA_MODEL_DIR=/path/to/deepseek41` if the folder is outside the checkout. Otherwise the default is
`models/deepseek41` under the checkout. [weights.json](../terminal/recipe/weights.json) lists the exact paths, sizes,
source revisions and SHA-256 digests.

- `terminal/.venv/bin/python terminal/tools/strata_weights.py --download` resumes partial files and verifies every digest.
- `terminal/.venv/bin/python terminal/tools/strata_weights.py --verify` reads all 319.30 GiB. Run it once for an existing download.
- `terminal/strata check` checks sizes, the first GGUF, the tokenizer, the expert profile and the run config without loading the model.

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

If the model directory is elsewhere, set `Environment="STRATA_MODEL_DIR=/absolute/path/to/deepseek41"` in the
unit under `[Service]` before reloading systemd. The unit runs in the user session. Shell exports are separate.
Keep `terminal/` on your PATH to use `strata-chat` from any directory. Exiting chat leaves the server running.
Use `systemctl --user stop strata-deepseek-1214` to free its memory.

## Connect a coding tool

Use the OpenAI-compatible base URL `http://127.0.0.1:8080/v1` and the ID returned by the server.

```sh
curl -fsS http://127.0.0.1:8080/v1/models | jq '.data[] | {id, limit, architecture}'
```

You should see `deepseek-v4.1-flash-gsq-rco-iq2_xxs`, `limit.context` of 1,048,576, `limit.output` of 393,216
and both text and image input. Clients can request a smaller output or set reasoning effort per request.
The server listens on loopback. Setup leaves your OpenCode configuration alone.

## Troubleshooting

- **No CUDA compiler.** Set `CUDACXX` to the full path of `nvcc` before setup. Check that `nvidia-smi -L` sees both cards.
- **Missing shard.** Set `STRATA_MODEL_DIR` to the directory that holds the first GGUF. Check the names above.
  The two Engram files go one level deeper. Verify the files before replacing one.
- **An old server answers.** Check `/v1/models` and the service name before starting another copy. The chat checks
  the served family and model ID before sending a message.
- **Little free VRAM.** Close other GPU applications. Check the two layer ranges and the number of resident
  experts in `terminal/.state/server.log`. A display can take memory on just one card.
- **Checking an engine build.** Run `ctest --test-dir engine/build --output-on-failure`. To check the HTTP library,
  run the following from the checkout after setup. These tests use a local mock server.

```sh
py="$PWD/terminal/.venv/bin/python"
lib=$("$py" -B terminal/tools/strata_runtime.py)
(cd "$lib/terminal" && "$py" -B -m unittest serve.test_dsv41_1214 serve.test_context_overflow)
```
