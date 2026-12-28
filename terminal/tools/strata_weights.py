#!/usr/bin/env python3
"""tools/strata_weights.py - set up DeepSeek-V4.1-Flash-1214, or check the files already on disk."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "recipe"
GATED_REPO = "orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF"


def model_dir() -> Path:
    return Path(os.environ.get("STRATA_MODEL_DIR", ROOT.parent / "models/deepseek41-orcarouter")).expanduser().resolve()


def manifest() -> dict:
    entries = json.loads((RECIPE / "weights.json").read_text())
    for name in entries:
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Invalid manifest path {name}")
    return entries


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate(path: Path, entry: dict, full=False) -> None:
    if not path.is_file() or path.stat().st_size != entry["bytes"]:
        raise ValueError(f"Missing or incomplete file {path} (expected {entry['bytes']} bytes)")
    if full and sha256(path) != entry["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path}. Inspect the file before replacing it.")


def required() -> dict:
    return {name: row for name, row in manifest().items() if row["required"]}


def transfer(repo: str) -> tuple[list[str], bytes | None, dict]:
    env = os.environ.copy()
    token = env.pop("HF_TOKEN", "").strip()
    cmd = ["curl", "-q", "--fail", "--location", "--proto", "=https", "--proto-redir", "=https", "--retry", "4"]
    header = None
    if repo == GATED_REPO:
        if not token or not token.isascii() or not token.isprintable() or " " in token:
            raise ValueError(f"Request access at https://huggingface.co/{GATED_REPO} "
                             "and set HF_TOKEN for the download")
        # Keep the token out of the command line, curl's environment and failure messages.
        cmd.extend(["--header", "@-"])
        header = f"Authorization: Bearer {token}\n".encode("ascii")
    return cmd, header, env


def expert_layout(entry: dict) -> tuple[bytes, list[tuple]]:
    """One direct GGUF of 40 shared experts and 341 routed ones. Keep each matrix in its source type."""
    def string(text: str) -> bytes:
        data = text.encode("ascii")
        return struct.pack("<Q", len(data)) + data

    plan = RECIPE / "experts-256g.csv"
    if (entry["repo"] != GATED_REPO or entry["path"] != "Mix-256G" or not re.fullmatch("[0-9a-f]{40}", entry["revision"])
            or sha256(plan) != entry["ranges_sha256"]):
        raise ValueError("Check the Mix-256G revision and matrix offsets")
    with plan.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    metadata = {
        "general.architecture": "strata.experts", "strata.experts.base": "Mix-128G",
        "strata.experts.source": GATED_REPO + "@" + entry["revision"],
    }
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(rows), len(metadata)))
    for key, value in metadata.items():
        header += string(key) + struct.pack("<I", 8) + string(value)
    offset = 0
    pieces = []
    seen = set()
    for r in rows:
        layer, expert, role = int(r["layer"]), r["expert"], r["matrix"]
        size, part, start = int(r["bytes"]), int(r["part"]), int(r["offset"])
        if (layer not in range(40) or not (expert == "shared" or expert.isdecimal() and int(expert) in range(384))
                or role not in ("gate", "up", "down") or part not in range(3, 8)
                or size not in range(256, 14 * 1024**2, 256) or not 0 <= start <= entry["parts"][str(part)] - size
                or not re.fullmatch("[0-9a-f]{64}", r["sha256"])):
            raise ValueError(f"Invalid Mix-256G range for layer {layer}, expert {expert}")
        name = f"blk.{layer}.expert.{expert}.{role}.weight"
        shape = (2304, 5120) if role == "down" else (5120, 2304)
        header += string(name) + struct.pack("<IQQIQ", 2, *shape, int(r["type"]), offset)
        pieces.append((part, start, size, r["sha256"]))
        offset += size
        seen.add((layer, expert, role))
    header += bytes(-len(header) % 32)
    triples = {(layer, expert) for layer, expert, _ in seen}
    if (len(rows) != 1143 or len(seen) != 1143 or len(triples) != 381 or len(header) + offset != entry["bytes"]
            or not all((i, "shared") in triples for i in range(40))):
        raise ValueError("Incomplete expert file")
    return bytes(header), pieces


def matrix(entry: dict, part: int, start: int, size: int, digest: str) -> bytes:
    name = f"DeepSeek-V4.1-Flash-1214-abliterated-Mix-256G-{part:05d}-of-00007.gguf"
    url = f"https://huggingface.co/{GATED_REPO}/resolve/{entry['revision']}/Mix-256G/{name}"
    cmd, header, env = transfer(GATED_REPO)
    cmd += ["--silent", "--show-error", "--connect-timeout", "15", "--max-time", "180",
            "--max-filesize", str(size), "--range", f"{start}-{start + size - 1}", "--write-out", "%{http_code}", url]
    response = subprocess.run(cmd, input=header, env=env, stdout=subprocess.PIPE, check=True).stdout
    data = response[:-3]
    if response[-3:] != b"206" or len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Expected the exact matrix in {name} at byte {start}. Check access and range support.")
    return data


def write_experts(part: Path, entry: dict) -> None:
    header, pieces = expert_layout(entry)
    # Resume at matrix boundaries. A short or corrupt matrix is read again, even if the file has its final size.
    with part.open("r+b" if part.exists() else "x+b") as output:
        if output.seek(0, os.SEEK_END) > entry["bytes"]:
            raise ValueError(f"Oversize file {part}")
        output.seek(0)
        if output.read(len(header)) != header:
            output.seek(0)
            output.write(header)
        for i, (shard, start, size, digest) in enumerate(pieces, 1):
            pos = output.tell()
            if hashlib.sha256(output.read(size)).hexdigest() != digest:
                output.seek(pos)
                output.write(matrix(entry, shard, start, size, digest))
            if i % 60 == 0:
                output.flush()
                os.fsync(output.fileno())
                print(f"Mix-256G matrices {i}/{len(pieces)}", flush=True)


def download(path: Path, entry: dict) -> None:
    if path.exists():
        validate(path, entry, full=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    size = part.stat().st_size if part.exists() else 0
    if part.is_symlink() or part.exists() and (not part.is_file() or part.stat().st_nlink != 1):
        raise ValueError(f"Expected a regular temporary file for {path}")
    if entry["component"] == "experts":
        write_experts(part, entry)
    elif size < entry["bytes"]:
        url = (f"https://huggingface.co/{entry['repo']}/resolve/{entry['revision']}/"
               f"{quote(entry['path'])}?download=true")
        cmd, header, env = transfer(entry["repo"])
        cmd += ["--continue-at", "-", "--output", str(part)]
        subprocess.run([*cmd, url], input=header, env=env, check=True)
    validate(part, entry, full=True)
    # Exclusive publication on the same filesystem, even if a file appeared meanwhile.
    os.link(part, path)
    part.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--download", action="store_true", help="Resume .part files, then verify every SHA-256")
    mode.add_argument("--verify", action="store_true", help="Read all required weights and compare every SHA-256")
    opts = parser.parse_args()
    base = model_dir()
    entries = required()
    if opts.download:
        base.mkdir(parents=True, exist_ok=True)
        missing = 0
        for name, row in entries.items():
            dest = base / name
            if dest.exists():
                validate(dest, row)
                continue
            part = dest.with_suffix(dest.suffix + ".part")
            missing += max(0, row["bytes"] - (part.stat().st_size if part.exists() else 0))
        if missing > shutil.disk_usage(base).free:
            raise SystemExit(f"Insufficient space on {base}. Additional bytes required for downloads = {missing}")
    for name, row in entries.items():
        print(name, flush=True)
        if opts.download:
            download(base / name, row)
        else:
            validate(base / name, row, full=opts.verify)
    print("All required files verified by SHA-256." if opts.download or opts.verify
          else "Required file sizes match. Use --verify for a full integrity check.")


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
