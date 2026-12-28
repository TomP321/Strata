#!/usr/bin/env python3
"""strata.py - check or start the DeepSeek-V4.1-Flash-1214-abliterated server.

Setup owns the downloads. A start reads the same recipe every time and writes only the machine's paths,
the read-only expert profile and the tokenizer to the private state directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile

from tools.strata_runtime import runtime
from tools.strata_weights import RECIPE, model_dir, required, sha256, validate

ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".state"
ENGINE = ROOT.parent / "engine/build/strata-dsv41"


def expert_profile(expected: str) -> bytes:
    """The engine reads one little-endian uint32 per expert, layer first (ds4_model.cu).

    The 40 trunk rows come first. Each of the 3 DSpark rows holds 128 scores and 256 zero pads.
    """
    scores = json.loads((RECIPE / "expert-scores.json").read_text())
    if (len(scores) != 43 or any(len(row) != 384 for row in scores)
            or any(type(n) is not int or not 0 <= n < 2**32 for row in scores for n in row)):
        raise ValueError("Expected 43 rows of 384 expert scores")
    if any(n for row in scores[40:] for n in row[128:]):
        raise ValueError("Expected 256 zero pads after the 128 scores in each DSpark row")
    data = struct.pack("<16512I", *(n for row in scores for n in row))
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("The expert scores do not match the 1214 profile")
    return data


def write_if_changed(path: Path, data: bytes) -> None:
    if path.is_file() and path.read_bytes() == data:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        out.write(data)
    os.replace(out.name, path)


def tokenizer(first: Path, out: Path) -> None:
    from strata_tokenizer import extract_dir

    # The first GGUF holds all five tokenizer files. Extract it once and check it on subsequent starts.
    hashes = json.loads((RECIPE / "tokenizer-hashes.json").read_text())
    if not out.is_dir():
        extract_dir(first, out)
    for name, digest in hashes.items():
        path = out / name
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f"Unexpected tokenizer file {path}. Check the first shard and move {out} aside.")


def copy_nodes() -> int:
    """A socket can expose more than one node. Use only nodes visible to the process."""
    cpus = os.sched_getaffinity(0)
    nodes = set()
    for cpu in cpus:
        nodes.update(p.name for p in Path(f"/sys/devices/system/cpu/cpu{cpu}").glob("node[0-9]*"))
    return 2 if len(nodes) > 1 else 1


def run_config(base: Path, state: Path, terminal: Path, nodes: int, workers: int) -> dict:
    from strata_control import dsv41_family as fam

    cfg = json.loads((RECIPE / "deepseek-1214.json").read_text())
    if (cfg["model_name"] != fam.MODEL_ID or cfg["arch"] != fam.ARCH or cfg["context"] != fam.DEFAULT_CONTEXT
            or cfg["max_output_tokens"] != fam.MAX_OUTPUT_TOKENS or cfg["parallel"] != 1
            or cfg["gpu"] != [0, 1] or cfg["env"]["DS4_SPLIT"] != "20,20" or cfg["reasoning_effort"] != "max"
            or cfg.get("mtp") is not True or cfg.get("drafting") != "auto"
            or cfg.get("dsv41_vision_device") != "gpu" or cfg.get("ui_vision_enabled") is not True):
        raise ValueError(f"Use the {fam.MODEL_NAME} run config shipped with this engine")
    if workers not in (12, 14) or nodes not in (1, 2):
        raise ValueError("Use 12 or 14 CPU workers and one or two NUMA nodes")
    profile = state / "expert-profile.bin"
    write_if_changed(profile, expert_profile(cfg.pop("profile_sha256")))
    cfg["env"]["DS4_COPY_NUMA"] = str(nodes)
    user = cfg["user_args"]
    user[user.index("{profile}")] = str(profile)
    user[user.index("--cpu-threads") + 1] = str(workers)
    cfg["env"]["DS4_EXPERT_OVERLAY"] = str(base / fam.EXPERT_FILE)
    cfg["dsv41_engram"] = str(base / fam.ENGRAM_DIR)
    mmproj = str(base / fam.MMPROJ_FILE)
    dspark = str(base / fam.DSPARK_FILE)
    args = ["--model", str(base / fam.MODEL_FILE), "--max-context", str(cfg.pop("context")),
            "--eos", str(fam.EOS_ID), "--gpus", "0,1", "--dspark-gguf", dspark,
            "--mmproj", mmproj, "--vision-mode", "gpu", "--vision-resident"]
    cfg.update(exe=str(ENGINE), cwd=str(terminal), args=args, args_written=list(args), state_epoch=2,
               dsv41_dspark=dspark, dsv41_mmproj=mmproj,
               tokenizer=str(state / "tokenizer"), log=str(state / "server.log"), lib_dirs=[])
    return cfg


def prepare() -> tuple[Path, Path, int]:
    terminal = runtime() / "terminal"
    if not (terminal.parent / ".ready").is_file() or not os.access(ENGINE, os.X_OK):
        raise ValueError("Run ./setup.sh first to install the server and build strata-dsv41")
    sys.path[:0] = [str(terminal), str(terminal / "tools")]
    from serve import dsv41_kind
    from strata_control import dsv41_family as fam

    base = model_dir()
    entries = required()
    for name, row in entries.items():
        validate(base / name, row)
    first = base / fam.MODEL_FILE
    validate(first, entries[fam.MODEL_FILE], full=True)
    STATE.mkdir(mode=0o700, exist_ok=True)
    tokenizer(first, STATE / "tokenizer")
    workers = int(os.environ.get("STRATA_CPU_THREADS", "12"))
    cfg = run_config(base, STATE, terminal, copy_nodes(), workers)
    dsv41_kind.engine_args(cfg, announce=False)
    path = STATE / "strata-deepseek41.json"
    write_if_changed(path, (json.dumps(cfg, indent=2) + "\n").encode())
    print(f"[strata] {cfg['shape_title']}, CUDA 0,1 (20 + 20), vision on GPU, DSpark drafting on",
          flush=True)
    print(f"[strata] {workers} CPU workers, {cfg['env']['DS4_COPY_NUMA']} NUMA copy group(s)", flush=True)
    return terminal, path, cfg["port"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("serve", "check"), default="serve")
    command = parser.parse_args().command
    terminal, cfg, port = prepare()
    if command == "check":
        print("[strata] File sizes, first shard, tokenizer, profile and run config checked. No model loaded.")
        return
    os.chdir(terminal)
    os.execv(sys.executable, [sys.executable, "-B", "serve/server.py", "--engine", "strata", "--config", str(cfg),
                             "--host", "127.0.0.1", "--port", str(port), "--strict-model"])


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except (OSError, ValueError, ImportError) as error:
        raise SystemExit(f"[strata] {error}") from error
