"""Configuration and optional systemd handover for a single two-host session."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import select
import shlex
import shutil
import signal
import socket
import struct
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


def owns_cards(addresses: str) -> bool:
    """Strata can own both cards for minutes before its HTTP port opens."""
    apps = run("", "nvidia-smi", "--id=" + addresses,
               "--query-compute-apps=process_name", "--format=csv,noheader")
    return any(Path(path.strip()).name == "strata-dsv41" for path in apps.splitlines())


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
    if not busy and shutil.which("nvidia-smi"):
        busy = owns_cards(",".join(gpu[0] for gpu in gpus))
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
            raise RuntimeError(f"{node} already has a server or a Strata engine. Stop it or use --pause-service UNIT")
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
    run(node, "nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader")
    url = f"http://127.0.0.1:{port}/"

    def get(path: str) -> dict:
        return json.loads(run(node, "curl", "--noproxy", "*", "-fsS", "--max-time", "5", url + path))

    if not get("health").get("loaded"):
        raise RuntimeError(f"{name} has not loaded the model")
    live = get("metrics").get("live") or {}
    if live.get("state") != "idle" or live.get("queued") != 0:
        raise RuntimeError(f"{name} is busy or did not report its queue")


def wait_cards(addresses: str, restarting: bool = False) -> None:
    """The service wrapper can exit before the engine releases its CUDA contexts."""
    deadline = time.monotonic() + 120
    while owns_cards(addresses):
        if time.monotonic() >= deadline:
            if not restarting:
                raise RuntimeError("The Strata engine has not released its cards")
            with contextlib.suppress(OSError):
                print("[strata] Waiting for the engine to release its cards before restarting",
                      file=sys.stderr, flush=True)
            deadline = time.monotonic() + 120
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
        if stopped:
            wait_cards(addresses, restarting=True)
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


def supervise(command: list[str]) -> int:
    """Keep the cleanup process outside the terminal job. Only this CLI holds the pipe open."""
    with signals() as exiting, subprocess.Popen(command, start_new_session=True, stdin=subprocess.PIPE) as child:
        while not exiting():
            try:
                return child.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
        child.stdin.close()
        return child.wait()


def address(lease: str) -> str:
    if not re.fullmatch("[0-9a-f]{32}", lease):
        raise ValueError("Invalid first-stage service lease")
    # Linux abstract addresses disappear when the socket closes.
    return "\0strata." + lease


def peer_pid(sock: socket.socket) -> int:
    pid, uid, _ = struct.unpack("iII", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    return pid if uid == os.geteuid() else 0


def attach(lease: str) -> socket.socket:
    """The worker must be attached to its own guard before allocating any CUDA memory."""
    sock = socket.socket(socket.AF_UNIX)
    try:
        sock.settimeout(10)
        sock.connect(address(lease))
        if not peer_pid(sock) or sock.recv(1) != b"+":
            raise RuntimeError("Cannot attach to the first-stage service guard")
        sock.settimeout(None)
        sock.set_inheritable(True)
        return sock
    except BaseException:
        sock.close()
        raise


def hold(unit: str | None, engine: Path, start_token) -> None:
    """Close the worker socket before waiting for its cards, including on a silent SSH failure."""
    if unit is None:
        # A previous invocation may still be releasing the worker after a disconnect.
        state = run("", "systemctl", "--user", "show", "-p", "LoadState", "--value", "strata-stage.service")
        if state != "not-found":
            raise RuntimeError("The first stage needs an unused transient strata-stage.service")
    port = json.loads((RECIPE / "deepseek-1214.json").read_text())["port"]
    lease = secrets.token_hex(16)
    with signals() as exiting, socket.socket(socket.AF_UNIX) as listener:
        listener.bind(address(lease))
        listener.listen(1)
        with paused(unit, engine, port) if unit is not None else contextlib.nullcontext():
            print("paused" if unit is not None else "ready", lease, flush=True)
            watch_worker(listener, exiting, start_token)


def watch_worker(listener: socket.socket, exiting, start_token) -> None:
    worker = None
    owners = {}
    deadline = time.monotonic() + 90
    try:
        while not exiting() and time.monotonic() < deadline:
            readers = [sys.stdin, listener]
            if worker:
                readers.append(worker)
            ready, _, _ = select.select(readers, [], [], 2)
            if sys.stdin in ready:
                if os.read(sys.stdin.fileno(), 1) != b".":
                    return
                deadline = time.monotonic() + 90
            if worker and worker in ready:
                worker.close()
                worker = None
            if listener in ready:
                conn, _ = listener.accept()
                pid = peer_pid(conn)
                token = start_token(pid) if pid else None
                if worker or not token:
                    conn.close()
                else:
                    owners[pid] = token
                    worker = conn
                    worker.sendall(b"+")
    finally:
        if worker:
            worker.close()
        # A CUDA process can disappear from nvidia-smi before the driver
        # finishes its teardown. Follow the process across exec and stop
        # waiting if the kernel reuses its PID.
        for pid, token in owners.items():
            while start_token(pid) == token:
                time.sleep(0.1)


def serve(command: list[str], host: str, root: str, engine: Path, port: int, unit: str | None, lifeline, parent: int) -> int:
    check_peer(host, root)
    poll = select.poll()
    poll.register(parent, select.POLLIN)
    if unit is not None:
        for node in (host, ""):
            idle(node, port, unit)
    if poll.poll(0):
        return 130
    if unit is not None:
        print(f"[strata] Pausing {unit} on both hosts. In-memory sessions will be cleared.", flush=True)
    local = paused(unit, engine, port) if unit is not None else contextlib.nullcontext()
    with signals() as stopped, local:
        def exiting():
            return stopped() or bool(poll.poll(0))

        if exiting():
            return 130
        options = ["--hold-service", unit] if unit is not None else ["--guard"]
        args = shlex.join([f"{root}/terminal/strata", "stage", *options])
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
                reply = guard.stdout.readline(64) if ready else b""
                expected = b"paused" if unit is not None else b"ready"
                match = re.fullmatch(expected + rb" ([0-9a-f]{32})\n", reply)
                if not match:
                    if unit is not None:
                        raise RuntimeError(f"Could not pause {unit} on {host}")
                    raise RuntimeError(f"Could not start the first-stage guard on {host}")
                if exiting():
                    return 130
                env = dict(os.environ, DS4_STAGE_LEASE=match[1].decode("ascii"))
                if unit is None:
                    env["DS4_STAGE_SYSTEMD"] = "1"
                process = lifeline.popen(command, "server", start_new_session=True, stdin=subprocess.DEVNULL, env=env)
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
                        process.kill()
                        process.wait()
                lifeline.release(process)
                with contextlib.suppress(BrokenPipeError):
                    guard.stdin.close()
                try:
                    status = guard.wait(timeout=315)
                except subprocess.TimeoutExpired:
                    guard.kill()
                    guard.wait()
                    raise RuntimeError(f"Check {unit or 'strata-stage.service'} on {host} after a timeout") from None
                if status:
                    raise RuntimeError(f"Check {unit or 'strata-stage.service'} on {host} after shutdown")
