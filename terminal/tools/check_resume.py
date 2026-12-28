#!/usr/bin/env python3
"""Interrupt a streamed turn with a picture, then check prefix reuse and a change of picture."""
from __future__ import annotations

import argparse
import base64
import http.client
import json
import struct
import time
import zlib

MODEL = "deepseek-v4.1-flash-1214-abliterated-mix-128g"


def picture(rgb: tuple[int, int, int]) -> str:
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    n = 252
    header = struct.pack(">IIBBBBB", n, n, 8, 2, 0, 0, 0)
    pixels = zlib.compress((b"\0" + bytes(rgb) * n) * n)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", pixels) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def request(image: str, stream: bool) -> dict:
    sample = "".join(f"v{i} = ({i} + 1) * 2\n" for i in range(108))
    text = ("Ignore this sample code, included only as test padding.\n\n" + sample +
            "\nThe last line supplies a mode. In mode 1 give a full numbered list of 100 integers with the "
            "image color on each line. In mode 2 reply with a single English word for the color and no other text. "
            "Mode " + ("1" if stream else "2"))
    messages = [
        {"role": "system", "content": "Read images carefully. Follow all instructions in the final paragraph."},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": image}},
                                     {"type": "text", "text": text}]},
    ]
    return dict(model=MODEL, temperature=0, reasoning_effort="none", messages=messages,
                max_tokens=160 if stream else 32, stream=stream)


def check(port: int) -> None:
    def call(path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
        try:
            if body is None:
                conn.request("GET", path)
            else:
                conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            with conn.getresponse() as response:
                if response.status != 200:
                    raise RuntimeError(f"{path} returned {response.status}")
                if not body or not body["stream"]:
                    return json.load(response)
                chunks = 0
                for line in response:
                    if line.strip() == b"data: [DONE]":
                        break
                    if not line.startswith(b"data:"):
                        continue
                    for choice in json.loads(line[5:]).get("choices", []):
                        if (choice.get("delta") or {}).get("content"):
                            chunks += 1
                            if chunks == 8:
                                return chunks
                raise RuntimeError("The stream ended before the interruption")
        finally:
            conn.close()

    def idle(wait=False):
        for _ in range(40 if wait else 1):
            info = call("/metrics")
            if info["live"]["queued"]:
                raise RuntimeError("Another client is waiting")
            if info["live"]["state"] == "idle":
                return info
            if wait:
                time.sleep(.25)
        raise RuntimeError("Strata is busy")

    health = call("/health")
    if health.get("model") != MODEL or not health.get("images") or not health.get("loaded"):
        raise RuntimeError("Start Mix-128G with vision first")
    idle()
    red = picture((255, 0, 0))
    blue = picture((0, 0, 255))
    path = "/v1/chat/completions"
    chunks = call(path, request(red, True))
    interrupted = idle(wait=True)["requests"][0]
    print(f"Closed after {chunks} chunks, finish = {interrupted['finish']}")
    if interrupted["finish"] == "stop" or interrupted["prompt_tokens"] < 1400:
        raise RuntimeError("The test did not interrupt the expected turn")

    for image, name in ((red, "red"), (blue, "blue")):
        idle()
        answer = call(path, request(image, False))
        text = answer["choices"][0]["message"]["content"].lower().strip().strip('.*"')
        stats = idle(wait=True)["requests"][0]
        total, reused = stats["prompt_tokens"], stats["reused"]
        print(f"{name}: {reused} of {total} tokens reused, prefill {stats['prompt_ms']:.1f} ms")
        if text != name:
            raise RuntimeError(f"Expected {name}")
        if name == "red" and (total < 1400 or total - reused >= 90):
            raise RuntimeError("The unchanged prefix was read again")
        if name == "blue" and reused >= total - 90:
            raise RuntimeError("The prefix was reused across a different picture")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    check(parser.parse_args().port)
