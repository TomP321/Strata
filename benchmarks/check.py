#!/usr/bin/env python3
"""Check one Python answer in a fresh, offline process for each group."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
CASES = tuple(f"{i:02d}" for i in range(1, 11))


def case_files(case: str) -> tuple[Path, Path]:
    if case not in CASES:
        raise ValueError(f"Unknown case {case}")
    paths = ROOT / "cases" / case / "prompt.txt", ROOT / "cases" / case / "test.py"
    manifest = {}
    for line in (ROOT / "cases.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        manifest[name] = digest
    for path in paths:
        name = path.relative_to(ROOT).as_posix()
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest.get(name):
            raise ValueError(f"Checksum mismatch for {name}")
    return paths


def groups(test: Path) -> list[str]:
    tree = ast.parse(test.read_text(encoding="utf-8"))
    names = [f.name for f in tree.body if isinstance(f, ast.FunctionDef) and f.name.startswith("test_")]
    if len(set(names)) != 10 or len(names) != 10 or not all(re.fullmatch(r"test_[a-z0-9_]+", n) for n in names):
        raise ValueError(f"Expected ten different test functions in {test}")
    return names


def command(venv: Path, folder: Path) -> list[str]:
    venv = venv.resolve()
    if not (venv / "pyvenv.cfg").is_file() or not (venv / "bin/python").is_file():
        raise ValueError("Set --venv to a dedicated Python 3.12 environment")
    args = [
        "/usr/bin/bwrap", "--die-with-parent", "--unshare-pid", "--unshare-net", "--unshare-ipc",
        "--unshare-uts", "--new-session", "--clearenv", "--ro-bind", "/usr", "/usr",
        "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
        "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
    ]
    for name in ("ld.so.cache", "passwd", "group", "hosts"):
        args += ["--ro-bind", "/etc/" + name, "/etc/" + name]
    args += ["--ro-bind", str(venv), "/venv", "--ro-bind", str(folder), "/case", "--chdir", "/case",
             "--cap-drop", "ALL"]
    env = {
        "HOME": "/tmp", "LANG": "C.UTF-8", "PATH": "/venv/bin:/usr/bin", "PYTHONHASHSEED": "0",
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "TF_NUM_INTRAOP_THREADS": "1", "TF_NUM_INTEROP_THREADS": "1", "TF_ENABLE_ONEDNN_OPTS": "0",
        "TF_CPP_MIN_LOG_LEVEL": "3", "CUDA_VISIBLE_DEVICES": "", "MPLCONFIGDIR": "/tmp",
    }
    for key, value in env.items():
        args += ["--setenv", key, value]
    return args + [
        "/usr/bin/prlimit", "--core=0", "--cpu=30", "--as=8589934592", "--nofile=256", "--fsize=8388608",
        "--", "/venv/bin/python", "-B", "-s", "-c",
    ]


def check(case: str, program: Path, venv: Path) -> list[str]:
    _, test = case_files(case)
    names = groups(test)
    failed = []
    with tempfile.TemporaryDirectory(prefix="strata-check-") as temp:
        folder = Path(temp)
        answer = folder / "soluzione.py"
        shutil.copyfile(program, answer)
        counters = program.with_name("metrics.json")
        if program.name == "soluzione.py" and counters.is_file():
            run = json.loads(counters.read_text(encoding="utf-8"))
            if run.get("case") != case or run.get("answer_sha256") != hashlib.sha256(answer.read_bytes()).hexdigest():
                raise ValueError("The case or answer does not match metrics.json")
            if run.get("finish") != "stop":
                print("Incomplete answer. No checks awarded.")
                return names
        shutil.copyfile(test, folder / "verifica.py")
        args = command(venv, folder)
        for name in names:
            body = f"import verifica; verifica.{name}(); print('PROVA_OK')"
            try:
                with tempfile.TemporaryFile() as output:
                    cp = subprocess.run(args + [body], stdout=output, stderr=subprocess.DEVNULL,
                                        stdin=subprocess.DEVNULL, timeout=60, check=False)
                    output.seek(0)
                    passed = cp.returncode == 0 and output.read().rstrip().endswith(b"PROVA_OK")
            except subprocess.TimeoutExpired:
                passed = False
            if not passed:
                failed.append(name)
            print(f"{'ok' if passed else 'FAIL':4}  {name}", flush=True)
    return failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("program", type=Path)
    parser.add_argument("--venv", type=Path, default=Path(sys.prefix))
    args = parser.parse_args()
    failed = check(args.case, args.program, args.venv)
    print(f"{args.case}   {10 - len(failed)}/10")
    return int(bool(failed))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        sys.exit(str(error))
