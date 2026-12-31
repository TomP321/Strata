"""Configuration and optional systemd handover for a single two-host session."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import select
import shlex
import signal
import socket
import subprocess
import sys
import time

RECIPE = Path(__file__).resolve().parents[1] / "recipe"
SSH = ["ssh", "-T", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "-oConnectTimeout=10",
       "-oForwardAgent=no", "-oClearAllForwardings=yes", "-oForwardX11=no",
       "-oServerAliveInterval=10", "-oServerAliveCountMax=3"]


def cpu_layout() -> tuple[int, int]:
    """Count cores, not sibling threads. The copy lanes bind to nodes 0 and 1."""
    cores = set()
    nodes = set()
    for cpu in os.sched_getaffinity(0):
        base = Path(f"/sys/devices/system/cpu/cpu{cpu}")
        nodes.update(p.name for p in base.glob("node[0-9]*"))
        try:
            cores.add((base / "topology/thread_siblings_list").read_text().strip())
        except OSError:
            pass
    groups = 2 if nodes == {"node0", "node1"} else 1
    return groups, 14 if len(cores) >= 14 else 12


def configure(cfg: dict, first: bool, chunk: int = 0) -> None:
    """Apply one stage's settings to a fresh copy of the one-host recipe."""
    recipe = json.loads((RECIPE / "combined-1214.json").read_text())
    args = cfg["user_args"]
    if (cfg["parallel"] != 1 or cfg["gpu"] != [0, 1] or args[args.index("--experts") + 1] != "6"
            or args[args.index("--tp") + 1] != "1"):
        raise ValueError("Combined mode uses one session, two local GPUs and all six routed experts")
    chunk = chunk or recipe["prefill_chunk"]
    if not 256 <= chunk <= recipe["prefill_chunk"]:
        raise ValueError("Invalid combined prompt buffer size")
    # The server reports the split within the local 20-layer stage.
    cfg["layer_split"] = "10"
    cfg["env"].update(recipe["env"])
    cfg["env"].update(recipe["first" if first else "last"])
    args[args.index("--prefill-chunk") + 1] = str(chunk)


def check_peer(host: str, root: str) -> None:
    if not re.fullmatch(r"(?!-)[-a-zA-Z0-9._@]+", host) or not re.fullmatch(r"/[^\r\n\x00]*", root):
        raise ValueError("Use an SSH host or alias and an absolute Strata path")


def run(host: str, *args: str, timeout: int = 30) -> str:
    command = [*SSH, "--", host, shlex.join(args)] if host else list(args)
    p = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    if p.returncode:
        raise RuntimeError(f"{host or 'local'} {args[0]} failed ({p.returncode})\n{p.stderr.strip()}")
    return p.stdout.strip()


def report(engine: Path) -> dict:
    lines = run("", str(engine), "--stage-info").splitlines()
    if len(lines) != 3 or not re.fullmatch(r"[\w.+-]+/[0-9a-f]{8}", lines[0]):
        raise ValueError("Rebuild the combined engine with ./setup.sh")
    gpus = [line.split() for line in lines[1:]]
    if any(len(gpu) != 3 for gpu in gpus) or len({gpu[0] for gpu in gpus}) != 2:
        raise ValueError("Combined mode needs two distinct local cards")
    # Both builds can target their own GPUs. Compare the wire version,
    # recipe and expected weights rather than machine-specific executables.
    files = ("deepseek-1214.json", "combined-1214.json", "expert-scores.json", "tokenizer-hashes.json", "weights.json")
    data = [json.loads((RECIPE / name).read_text()) for name in files]
    recipe = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    boot = hashlib.sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest()
    with socket.socket() as sock:
        sock.settimeout(1)
        busy = sock.connect_ex(("127.0.0.1", data[0]["port"])) == 0
    return dict(engine=lines[0], recipe=recipe, boot=boot, busy=busy,
                cards=[(bus, int(mib), int(sm)) for bus, mib, sm in gpus])


def check(engine: Path, host: str, root: str, allow_busy: bool) -> int:
    check_peer(host, root)
    local = report(engine)
    out = run(host, f"{root}/terminal/strata", "stage", "--check", timeout=180)
    try:
        first = json.loads(out)
    except json.JSONDecodeError as error:
        raise ValueError("Expected the first stage report. Check the version and SSH login output") from error
    if not isinstance(first, dict) or first.keys() != local.keys():
        raise ValueError("Invalid first stage report")
    if first["boot"] == local["boot"]:
        raise ValueError("The first stage must be on a different machine")
    if first["engine"] != local["engine"] or first["recipe"] != local["recipe"]:
        raise ValueError("Use the same Strata version, protocol, model manifest and recipes on both hosts")
    chunk = json.loads((RECIPE / "combined-1214.json").read_text())["prefill_chunk"]
    for node, info in ((host, first), ("local", local)):
        if not allow_busy and info["busy"]:
            raise RuntimeError(f"{node} already has a server on the Strata port. Stop it or use --pause-service UNIT")
        cards = info["cards"]
        if (not isinstance(cards, list) or len(cards) != 2 or
                any(not isinstance(c, (tuple, list)) or len(c) != 3 or
                    type(c[1]) is not int or c[1] <= 0 or type(c[2]) is not int or c[2] < 80 for c in cards)):
            raise ValueError(f"{node} needs two Ampere or newer CUDA cards for the combined build")
        if cards[0][2] != cards[1][2]:
            print(f"[strata] {node} has different GPU architectures. Local prefill sharing is disabled.", flush=True)
        capacity = min(mib for _, mib, _ in cards)
        if capacity < 15 * 1024:
            chunk = min(chunk, 1024 if capacity >= 12 * 1024 else 512)
        print(f"[strata] {node} CUDA " + ", ".join(f"sm_{sm} {mib} MiB" for _, mib, sm in cards), flush=True)
    return chunk


def idle(node: str, port: int, unit: str) -> None:
    name = node or "local"
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9@._-]*\.service", unit):
        raise ValueError("Use a systemd service name ending in .service")
    if run(node, "systemctl", "is-active", unit) != "active":
        raise RuntimeError(f"{name} {unit} is not active")
    url = f"http://127.0.0.1:{port}/"

    def get(path: str) -> dict:
        return json.loads(run(node, "curl", "--noproxy", "*", "-fsS", "--max-time", "5", url + path))

    if not get("health").get("loaded"):
        raise RuntimeError(f"{name} has not loaded the model")
    live = get("metrics").get("live") or {}
    if live.get("state") != "idle" or live.get("queued") != 0:
        raise RuntimeError(f"{name} is busy or did not report its queue")


def wait_cards(addresses: str) -> None:
    """The service wrapper can exit before the engine releases its CUDA contexts."""
    deadline = time.monotonic() + 120
    while True:
        apps = run("", "nvidia-smi", "--id=" + addresses,
                   "--query-compute-apps=process_name", "--format=csv,noheader")
        if not any(Path(path.strip()).name == "strata-dsv41" for path in apps.splitlines()):
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("The Strata engine has not released its cards")
        time.sleep(1)


@contextlib.contextmanager
def paused(unit: str, engine: Path, port: int):
    """Restart only the local service. Each host owns its own cleanup."""
    addresses = ",".join(bus for bus, _, _ in report(engine)["cards"])
    idle("", port, unit)
    stopped = False
    try:
        run("", "sudo", "-n", "systemctl", "stop", unit, timeout=180)
        stopped = True
        wait_cards(addresses)
        yield
    finally:
        try:
            if stopped:
                wait_cards(addresses)
        finally:
            # A disconnected SSH client can already have closed stderr.
            with contextlib.suppress(OSError):
                print(f"[strata] Restarting {unit} on {socket.gethostname()}", file=sys.stderr, flush=True)
            run("", "sudo", "-n", "systemctl", "start", unit, timeout=180)


@contextlib.contextmanager
def signals():
    exiting = False

    def stop(signum, frame):
        nonlocal exiting
        exiting = True

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM)}
    try:
        yield lambda: exiting
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def hold(unit: str, engine: Path) -> None:
    """The SSH input closes on exit. A timeout also covers a silent link failure."""
    port = json.loads((RECIPE / "deepseek-1214.json").read_text())["port"]
    with signals() as exiting, paused(unit, engine, port):
        print("paused", flush=True)
        while not exiting():
            ready, _, _ = select.select([sys.stdin], [], [], 90)
            if not ready or os.read(sys.stdin.fileno(), 1) != b".":
                break


def serve(command: list[str], host: str, root: str, engine: Path, port: int, unit: str) -> int:
    check_peer(host, root)
    for node in (host, ""):
        idle(node, port, unit)
    print(f"[strata] Pausing {unit} on both hosts. In-memory sessions will be cleared.", flush=True)
    with signals() as exiting, paused(unit, engine, port):
        if exiting():
            return 130
        args = shlex.join([f"{root}/terminal/strata", "stage", "--hold-service", unit])
        with subprocess.Popen([*SSH, "--", host, args], start_new_session=True,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as guard:
            process = None
            try:
                deadline = time.monotonic() + 315
                while not exiting() and time.monotonic() < deadline:
                    ready, _, _ = select.select([guard.stdout], [], [], 1)
                    if ready:
                        break
                else:
                    ready = []
                if not ready or guard.stdout.readline() != b"paused\n":
                    raise RuntimeError(f"Could not pause {unit} on {host}")
                if exiting():
                    return 130
                process = subprocess.Popen(command, start_new_session=True)
                while not exiting():
                    if guard.poll() is not None:
                        raise RuntimeError(f"Lost the service connection to {host}")
                    guard.stdin.write(b".")
                    guard.stdin.flush()
                    try:
                        return process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        pass
                return 0
            finally:
                if process and process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                with contextlib.suppress(BrokenPipeError):
                    guard.stdin.close()
                try:
                    status = guard.wait(timeout=315)
                except subprocess.TimeoutExpired:
                    guard.kill()
                    guard.wait()
                    raise RuntimeError(f"Check {unit} on {host} after a timeout") from None
                if status:
                    raise RuntimeError(f"Check {unit} on {host} after shutdown")
