#!/usr/bin/env python3
"""tools/strata_runtime.py - set up the shared serve/ library at the revision this engine uses.

Setup reads the committed files from Git. Starting the model never fetches a file or updates a checkout.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = "https://github.com/Niko1221/Strata.git"
REV = "715c2c3b1d19d4b87b1a930e20a3286d25765d11"
PATCH = ROOT / "serve/deepseek41.patch"
LOCAL_FILES = ("serve/dsv41_kind.py", "serve/test_dsv41_1214.py", "strata_control/dsv41_family.py")
# Imports of the pinned serve/ library. Keep setup, the model catalog, presets and the updater out of the installation.
CONTROL = frozenset("""
    __init__ acquisition atomic cgroup_memory childenv conversation_cache_size draft_layer drafting engine_component
    gpu_fit gpu_roles hipblaslt_tuning ling32_family ling32_fit longpath nemochonk_family offline paths private_files
    procs reader_room replica_profile speed_switches state_epoch sysinfo targets tls user_args vision_reader vram_fit
""".split())


def version() -> str:
    contents = Path(__file__).read_bytes() + PATCH.read_bytes()
    for name in LOCAL_FILES:
        contents += (ROOT / name).read_bytes()
    return REV[:12] + "-" + hashlib.sha256(contents).hexdigest()[:16]


def runtime() -> Path:
    return ROOT / ".runtime" / version()


def git(directory, *args, read=False):
    result = subprocess.run(
        ["git", "-C", str(directory), *args], check=True,
        stdout=subprocess.PIPE if read else None,
    )
    return result.stdout


def library_file(name: str) -> bool:
    # Do not install the application, model manager, native engines, benchmarks or packs.
    if name.removeprefix("terminal/") in LOCAL_FILES:
        return False
    if name.startswith("terminal/strata_control/"):
        return name.endswith(".py") and Path(name).stem in CONTROL
    if name in {"LICENSE", "terminal/serve/chat_template.jinja",
                "terminal/serve/fixtures/deepseek41/chat_template.jinja",
                "terminal/tools/strata_tokenizer.py", "terminal/tools/gguf_reader.py",
                "terminal/serve/test_context_overflow.py"}:
        return True
    if name.startswith("terminal/serve/web/"):
        return True
    if not name.startswith("terminal/serve/") or Path(name).name.startswith("glimmer_"):
        return False
    return (name.endswith(".py") and not Path(name).name.startswith("test_")
            and "/fixtures/" not in name and not name.endswith("/mcp_fake_server.py"))


def install(source: Path | None = None) -> Path:
    target = runtime()
    if (target / ".ready").is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        tmp = Path(tmp)
        remote = source is None
        if remote:
            source = tmp / "objects"
            git(tmp, "init", "-q", str(source))
            git(source, "remote", "add", "origin", UPSTREAM)
            git(source, "fetch", "--quiet", "--no-tags", "--depth=1", "--filter=blob:none", "origin", REV)
        names = git(source, "ls-tree", "-r", "--name-only", REV, "--", "LICENSE", "terminal", read=True)
        paths = [name for name in names.decode().splitlines() if library_file(name)]
        if "terminal/serve/server.py" not in paths:
            raise RuntimeError("The pinned Strata HTTP runtime is incomplete")
        if remote:
            # Fetch the selected blobs together.
            git(source, "checkout", "-q", REV, "--", *paths)
        lib = tmp / "lib"
        lib.mkdir()
        # A local source may have uncommitted changes. Take only the pinned blobs, as with a fresh fetch.
        for name in paths:
            dest = lib / name
            if not dest.resolve().is_relative_to(lib):
                raise RuntimeError(f"Unexpected upstream entry {name}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if remote:
                src = source / name
                if src.is_symlink() or not src.is_file():
                    raise RuntimeError(f"Unexpected upstream file {name}")
                shutil.copyfile(src, dest)
            else:
                dest.write_bytes(git(source, "cat-file", "blob", f"{REV}:{name}", read=True))
        for name in LOCAL_FILES:
            shutil.copyfile(ROOT / name, lib / "terminal" / name)
        # A Git worktree above this directory can cause git apply to skip every file.
        subprocess.run(["patch", "--batch", "--forward", "--fuzz=0", "-s", "-p1",
                        "-i", str(PATCH)], cwd=lib, check=True)
        if b"svc.model_output_limit = model_limit" not in (lib / "terminal/serve/server.py").read_bytes():
            raise RuntimeError("The 1214 patch was not applied")
        (lib / ".ready").write_text(REV + "\n")
        lib.rename(target)
    return target


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Local Git checkout containing the pinned Strata commit")
    print(install(parser.parse_args().source))
