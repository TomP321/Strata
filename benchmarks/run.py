#!/usr/bin/env python3
"""Run one case through OpenCode in an empty project and keep the answer and counters."""
from __future__ import annotations

import argparse
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time

from check import CASES, case_files

MODEL = "deepseek-v4.1-flash-1214-abliterated-mix-128g"
CONTEXT = 1048576
OUTPUT = 393216


def client(home: Path, work: Path) -> list[str]:
    """Only the disposable home and empty project are writable outside the sandbox."""
    cmd = [
        "/usr/bin/bwrap", "--die-with-parent", "--unshare-pid", "--clearenv", "--ro-bind", "/usr", "/usr",
        "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
        "--tmpfs", "/tmp", "--dev", "/dev", "--proc", "/proc",
    ]
    for name in ("ld.so.cache", "passwd", "group", "hosts", "nsswitch.conf"):
        cmd += ["--ro-bind", "/etc/" + name, "/etc/" + name]
    for name in ("node", "opencode"):
        path = shutil.which(name)
        if path is None:
            raise ValueError(f"{name} must be on PATH")
        cmd += ["--ro-bind", path, "/" + name]
    env = {
        "HOME": "/home/tester", "USER": "tester", "LOGNAME": "tester", "PATH": "/:/usr/bin:/bin",
        "SHELL": "/bin/bash", "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1",
        "XDG_CONFIG_HOME": "/home/tester/.config", "XDG_STATE_HOME": "/home/tester/.local/state",
        "XDG_DATA_HOME": "/home/tester/.local/share", "XDG_CACHE_HOME": "/home/tester/.cache",
        "OPENCODE_DISABLE_MODELS_FETCH": "1", "OPENCODE_DISABLE_AUTOUPDATE": "1",
        "NO_PROXY": "localhost,127.0.0.1",
    }
    for key, value in env.items():
        cmd += ["--setenv", key, value]
    return cmd + ["--dir", "/home", "--bind", str(home), "/home/tester",
                  "--bind", str(work), "/progetto", "--chdir", "/progetto"]


def config(port: int, token: str) -> dict:
    model = {
        "name": "DeepSeek V4.1 Flash", "reasoning": True, "tool_call": True,
        "limit": {"context": CONTEXT, "output": OUTPUT}, "options": {"reasoningEffort": "max"},
        "variants": {"max": {"reasoningEffort": "max"}},
    }
    provider = {
        "npm": "@ai-sdk/openai-compatible", "name": "Flash", "models": {"strata": model},
        "options": {"baseURL": f"http://127.0.0.1:{port}/v1", "apiKey": token},
    }
    return {"model": "llama-cpp/strata", "provider": {"llama-cpp": provider}, "permission": {"*": "deny"}}


def normalize(request: dict, prompt: str, reproduce: bool = False) -> str:
    """Compare the complete request before substituting the hosted model name."""
    if request.get("model") != "strata" or request.get("reasoning_effort") != "max" or not request.get("stream"):
        raise ValueError("Expected a streamed request with max effort")
    parts = []
    for msg in request["messages"]:
        if msg["role"] != "user":
            continue
        value = msg.get("content")
        if value == '"' + prompt.replace('"', '\\"') + '"':
            value = msg["content"] = prompt
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, list):
            parts.extend(x.get("text", "") for x in value if isinstance(x, dict))
    if parts != [prompt]:
        raise ValueError("Unexpected user message")
    for field in ("tools", "tool_choice", "parallel_tool_calls"):
        request.pop(field, None)
    if reproduce:
        if request.get("max_completion_tokens") != 256000:
            raise ValueError("Expected the OpenCode 2.1.4 completion limit")
        system = [m for m in request["messages"] if m["role"] == "system"]
        if len(system) != 1 or not isinstance(system[0].get("content"), str):
            raise ValueError("Expected one system message")
        # A run can cross midnight. Keep the system date used for the published prompts.
        content, count = re.subn(r"(?m)^Today's date: [A-Z][a-z]{2} [A-Z][a-z]{2} [0-9]{2} [0-9]{4}$",
                                 "Today's date: Sun Dec 27 2026", system[0]["content"])
        if count != 1:
            raise ValueError("Could not identify the OpenCode system date")
        system[0]["content"] = content
    else:
        request.pop("max_completion_tokens", None)
    request.update(max_tokens=OUTPUT, stream_options={"include_usage": True}, thinking={"type": "enabled"})
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()


def connect(key: str | None):
    if key:
        return http.client.HTTPSConnection("api.deepseek.com", timeout=300), {"Authorization": f"Bearer {key}"}
    return http.client.HTTPConnection("127.0.0.1", 8080, timeout=300), {}


def preflight(key: str | None) -> None:
    def get(path: str) -> dict:
        conn, headers = connect(key)
        try:
            conn.request("GET", path, headers=headers)
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError(f"{path} returned {response.status}")
            return json.load(response)
        finally:
            conn.close()

    if key:
        api = next((x for x in get("/models")["data"] if x["id"] == "deepseek-flash"), {})
        if (api.get("context_window") != CONTEXT or api.get("max_output_tokens") != OUTPUT
                or "max" not in api.get("effort", {}).get("supported_levels", [])):
            raise ValueError("The hosted model or its limits have changed")
    else:
        info = get("/metrics")
        engine = info["engine"]
        if (get("/health").get("model") != MODEL or engine.get("max_context") != CONTEXT
                or engine.get("drafting") != "dspark" or engine.get("images") is not True):
            raise ValueError("Start the Mix-128G recipe with MTP and vision")
        if info["live"]["state"] != "idle" or info["live"]["queued"]:
            raise ValueError("Strata is busy")


def observe(line: bytes, metrics: dict, elapsed: float) -> None:
    if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
        return
    try:
        event = json.loads(line[5:])
    except ValueError:
        return
    for field in ("usage", "timings"):
        if event.get(field):
            metrics[field] = event[field]
    for choice in event.get("choices") or []:
        delta = choice.get("delta") or {}
        for field in ("reasoning_content", "content"):
            if delta.get(field):
                metrics.setdefault("first_" + field, elapsed)
        if choice.get("finish_reason"):
            metrics["finish"] = choice["finish_reason"]


def relay(token: str, prompt: str, key: str | None, expected: str | None, dry: bool, metrics: dict,
          reproduce: bool):
    lock = threading.Lock()

    class Relay(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if (self.path != "/v1/chat/completions" or self.headers.get("Authorization") != "Bearer " + token
                    or not lock.acquire(blocking=False)):
                self.send_error(400)
                return
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 100000:
                    raise ValueError("Unexpected request size")
                request = json.loads(self.rfile.read(size))
                digest = normalize(request, prompt, reproduce)
                if expected and digest != expected:
                    raise ValueError("Request hashes differ")
            except (TypeError, KeyError, ValueError) as error:
                metrics["error"] = str(error)
                self.send_error(400)
                return
            metrics.update(request_hash=digest, effort="max", max_tokens=OUTPUT)
            if "max_completion_tokens" in request:
                metrics["max_completion_tokens"] = request["max_completion_tokens"]
            if dry:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"index":0,"delta":{"content":"OK"},"finish_reason":"stop"}]}\n\n'
                                 b'data: [DONE]\n\n')
                return
            if key:
                request["model"] = "deepseek-flash"
            conn, headers = connect(key)
            headers.update({"Content-Type": "application/json", "Connection": "close"})
            start = time.monotonic()
            try:
                path = "/chat/completions" if key else "/v1/chat/completions"
                conn.request("POST", path, json.dumps(request).encode(), headers)
                response = conn.getresponse()
                if response.status != 200:
                    metrics["error"] = f"Model returned HTTP {response.status}"
                    self.send_error(400)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                while line := response.readline():
                    observe(line, metrics, time.monotonic() - start)
                    self.wfile.write(line)
            except (OSError, http.client.HTTPException):
                metrics["error"] = "Stream interrupted"
            finally:
                metrics["request_s"] = time.monotonic() - start
                conn.close()

    return ThreadingHTTPServer(("127.0.0.1", 0), Relay)


def run(case: str, prompt: str, key: str | None, expected: str | None, dry: bool,
        reproduce: bool = False) -> tuple[str, dict]:
    token = secrets.token_hex(24)
    metrics = {"case": case, "model": "deepseek-flash" if key else MODEL}
    with tempfile.TemporaryDirectory(prefix="strata-coding-") as temp:
        home, project = Path(temp) / "home", Path(temp) / "project"
        project.mkdir()
        settings = home / ".config/opencode/opencode.json"
        settings.parent.mkdir(parents=True)
        subprocess.run(["git", "init", "-q", str(project)], check=True)
        with relay(token, prompt, key, expected, dry, metrics, reproduce) as server:
            settings.write_text(json.dumps(config(server.server_port, token)))
            args = client(home, project) + [
                "opencode", "run", "--standalone", "--format", "json", "--model", "llama-cpp/strata#max",
                "--title", "Prova di programmazione " + case, prompt,
            ]
            threading.Thread(target=server.serve_forever, daemon=True).start()
            start = time.monotonic()
            try:
                cp = subprocess.run(args, capture_output=True, text=True, stdin=subprocess.DEVNULL, check=False)
                metrics["total_s"] = time.monotonic() - start
            finally:
                server.shutdown()

    if "error" in metrics:
        raise ValueError(metrics["error"])
    if "request_hash" not in metrics:
        raise ValueError("No OpenCode request received. Check Bubblewrap, Node and the OpenCode binary")
    if dry:
        if cp.returncode:
            raise ValueError("OpenCode did not finish the dry run")
        return "", metrics
    if not metrics.get("finish") or (cp.returncode and metrics["finish"] != "length"):
        raise ValueError("Incomplete OpenCode run")
    parts = []
    for line in cp.stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") == "tool_use":
            raise ValueError("Unexpected tool call")
        if event.get("type") == "text":
            parts.append(event["part"]["text"])
    answer = "".join(parts).strip()
    fence = re.fullmatch(r"\x60{3}[a-zA-Z0-9_+-]*[ \t]*\n([\s\S]*?)\s*\x60{3}", answer)
    metrics["fences_removed"] = bool(fence)
    return (fence[1] if fence else answer) + "\n", metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Hash the request without contacting a model")
    mode.add_argument("--deepseek", action="store_true", help="Use the paid DeepSeek API for this one case")
    parser.add_argument("--expect", help="Require a matching request SHA-256 before forwarding")
    parser.add_argument("--reproduce", action="store_true",
                        help="Use the published system date and OpenCode completion limit")
    parser.add_argument("--out", type=Path, help="New directory for the answer and counters")
    args = parser.parse_args()
    prompt, _ = case_files(args.case)
    key = os.environ.pop("DEEPSEEK_API_KEY", "").strip() if args.deepseek else None
    if args.deepseek and not key:
        parser.error("--deepseek requires DEEPSEEK_API_KEY")
    if not args.dry_run:
        if not args.out:
            parser.error("--out is required for a live run")
        preflight(key)
        args.out.mkdir(parents=True, exist_ok=False)
    code, metrics = run(args.case, prompt.read_text(encoding="utf-8"), key, args.expect, args.dry_run,
                        args.reproduce)
    print(metrics["request_hash"])
    if not args.dry_run:
        answer = code.encode("utf-8")
        metrics["answer_sha256"] = hashlib.sha256(answer).hexdigest()
        (args.out / "soluzione.py").write_bytes(answer)
        (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print(f"{metrics['finish']} after {metrics['total_s']:.2f} s")


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError, http.client.HTTPException) as error:
        sys.exit(str(error))
