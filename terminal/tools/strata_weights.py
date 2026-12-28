#!/usr/bin/env python3
"""tools/strata_weights.py - set up DeepSeek-V4.1-Flash-1214, or check the files already on disk."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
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


def download(path: Path, entry: dict) -> None:
    if path.exists():
        validate(path, entry, full=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    size = part.stat().st_size if part.exists() else 0
    if size < entry["bytes"]:
        url = (f"https://huggingface.co/{entry['repo']}/resolve/{entry['revision']}/"
               f"{quote(entry['path'])}?download=true")
        env = os.environ.copy()
        token = env.pop("HF_TOKEN", "").strip()
        cmd = ["curl", "-q", "--fail", "--location", "--proto", "=https",
               "--retry", "4", "--continue-at", "-", "--output", str(part)]
        header = None
        if entry["repo"] == GATED_REPO:
            if not token or not token.isascii() or not token.isprintable() or " " in token:
                raise ValueError(f"Request access at https://huggingface.co/{GATED_REPO} "
                                 "and set HF_TOKEN for the download")
            # Keep the token out of the command line, curl's environment and failure messages.
            cmd.extend(["--header", "@-"])
            header = f"Authorization: Bearer {token}\n".encode("ascii")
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
