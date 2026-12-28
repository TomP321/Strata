#!/usr/bin/env python3
"""Regenerate the expert map from the files the Terminal uses to install the model."""
from __future__ import annotations

import argparse
import csv
import hashlib
from html import escape
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "terminal/recipe"
DOCS = ROOT / "docs"
PARTS = ("gate", "up", "down")
TYPES = {8: "Q8_0", 14: "Q6_K", 18: "IQ3_XXS", 21: "IQ3_S", 22: "IQ2_S", 39: "MXFP4"}


def read_layers() -> list[dict]:
    """Only mark an ID when all three matrices agree with the download plan."""
    plan = RECIPE / "experts-256g.csv"
    manifest = json.loads((RECIPE / "weights.json").read_text(encoding="utf-8"))
    packs = [entry for entry in manifest.values() if entry.get("component") == "experts"]
    if len(packs) != 1 or hashlib.sha256(plan.read_bytes()).hexdigest() != packs[0]["ranges_sha256"]:
        raise ValueError("Check the Mix-256G download plan")
    matrices = {}
    with plan.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = int(row["layer"]), row["expert"], row["matrix"]
            if key in matrices:
                raise ValueError(f"Duplicate matrix {key}")
            matrices[key] = TYPES[int(row["type"])]

    layers = []
    with (RECIPE / "layers.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            layer = int(row["layer"])
            gpu = int(row["device"])
            ids = sorted(map(int, row["selected_ids"].split()))
            if (layer != len(layers) or gpu != layer // 20 or row["routed_experts"] != "384"
                    or row["routed_per_token"] != "6" or row["router"] != "F32" or not ids
                    or len(ids) != len(set(ids)) or not set(ids) <= set(range(384))):
                raise ValueError(f"Check the IDs for layer {layer}")
            item = {"layer": layer, "gpu": gpu, "ids": ids}
            for topic in ("ai", "security", "field", "recurring"):
                item[topic] = sorted(map(int, row[topic + "_ids"].split()))
            added = item["ai"] + item["security"] + item["field"] + item["recurring"]
            if len(set(added)) != len(added) or not set(added) <= set(ids):
                raise ValueError(f"Check the calibration IDs for layer {layer}")
            for kind in ("base", "selected", "shared"):
                item[kind] = [row[kind + "_" + part] for part in PARTS]
            for expert in ["shared", *map(str, ids)]:
                expected = item["shared" if expert == "shared" else "selected"]
                for name, fmt in zip(PARTS, expected):
                    if matrices.pop((layer, expert, name), None) != fmt:
                        raise ValueError(f"Check layer {layer}, expert {expert}, {name}")
            if not all(name in {"IQ1_S", "IQ1_M", "IQ2_XXS"} for name in item["base"]):
                raise ValueError(f"Check the Mix-128G formats for layer {layer}")
            if item["field"] and item["selected"] != ["MXFP4"] * 3:
                raise ValueError(f"Check the MXFP4 matrices for layer {layer}")
            layers.append(item)
    if len(layers) != 40 or matrices or any(item["shared"] != ["Q6_K", "Q8_0", "Q6_K"] for item in layers):
        raise ValueError("The map must cover all 40 shared experts and every selected expert")
    counts = [sum(len(item[key]) for item in layers) for key in ("ids", "ai", "security", "field", "recurring")]
    if counts != [398, 11, 10, 51, 6]:
        raise ValueError("Check the 398 selected experts and the four calibration groups")
    return layers


def svg(layers: list[dict]) -> str:
    """One unit on the horizontal axis is one expert ID. The shared column is separate."""
    total = sum(len(row["ids"]) for row in layers)
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="548" viewBox="0 0 1040 548"',
        '     font-family="system-ui, sans-serif" font-size="14" fill="#192d38" role="img" aria-labelledby="title info">',
        '  <title id="title">DeepSeek V4.1 Flash 1214</title>',
        f'  <desc id="info">{total} routed experts from Mix-256G in green and 40 shared in amber. '
        'Brown squares mark 51 from Python code reviews. Red triangles mark six frequent IDs.</desc>',
        '  <rect x="1" y="1" width="1038" height="546" rx="14" fill="#fbfcfc" stroke="#cdd8dd"/>',
    ]

    def text(x, y, value, attrs=""):
        parts.append(f'  <text x="{x}" y="{y}"{attrs}>{escape(str(value))}</text>')

    def rect(x, y, width, height, color):
        parts.append(f'  <rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{color}"/>')

    base, selected, shared = "#dae4ea", "#00745e", "#c17016"
    for start, color, label in ((27, base, f"Mix-128G · {40 * 384 - total:,}"),
                                (210, selected, f"Mix-256G · {total}"),
                                (375, shared, "S · 40 × Q6_K / Q8_0 / Q6_K")):
        rect(start, 23, 16, 16, color)
        text(start + 24, 37, label, ' font-weight="600" font-size="15"')

    def marker(x, y, topic):
        if topic == "ai":
            parts.append(f'  <path d="M{x} {y - 5}l5 5 -5 5 -5 -5z" fill="#264ba6" stroke="white"/>')
        elif topic == "recurring":
            parts.append(f'  <path d="M{x} {y - 5}l5 9h-10z" fill="#c13224" stroke="white"/>')
        elif topic == "field":
            parts.append(f'  <rect x="{x - 3.5}" y="{y - 3.5}" width="7" height="7" fill="#99512b" stroke="white"/>')
        else:
            parts.append(f'  <circle cx="{x}" cy="{y}" r="4.5" fill="#882861" stroke="white"/>')

    for pos, topic, label in ((650, "ai", "AI"), (731, "security", "SEC"),
                              (826, "field", "Code"), (932, "recurring", "Freq.")):
        marker(pos, 31, topic)
        count = sum(len(row[topic]) for row in layers)
        text(pos + 12, 37, f"{label} · {count}", ' font-size="14" font-weight="600"')
    rect(24, 55, 992, 1, "#cdd8dd")
    rect(520, 69, 1, 455, "#cdd8dd")
    for gpu in (0, 1):
        block = [row for row in layers if row["gpu"] == gpu]
        x = 81 + gpu * 506
        count = sum(len(row["ids"]) for row in block)
        text(x - 55, 85, f"GPU {gpu}", ' font-size="19" font-weight="700"')
        text(x + 386, 85, f"{count} × Mix-256G", ' text-anchor="end" fill="#00745e" font-weight="600"')
        text(x - 31, 112, "L", ' text-anchor="end" font-weight="600"')
        text(x - 16, 112, "S", ' fill="#8a4c10" font-weight="600"')
        text(x + 414, 112, "Σ", ' text-anchor="end" font-weight="600"')
        for n in (0, 64, 128, 192, 256, 320, 383):
            anchor = "start" if n == 0 else "end" if n == 383 else "middle"
            text(x + n, 112, "ID 0" if n == 0 else n, f' text-anchor="{anchor}" fill="#506571"')
        for offset, row in enumerate(block):
            y = 124 + 20 * offset
            text(x - 31, y + 12, row["layer"], ' text-anchor="end"')
            rect(x - 17, y, 10, 14, shared)
            rect(x, y, 384, 14, base)
            for n in range(64, 384, 64):
                rect(x + n, y, 1, 14, "#ffffff")
            for expert in row["ids"]:
                rect(x + expert, y - 1, 1, 16, selected)
                parts.append(f'  <circle cx="{x + expert + .5}" cy="{y + 7}" r="1.5" fill="{selected}"/>')
            for topic in ("ai", "security", "field", "recurring"):
                for expert in row[topic]:
                    marker(x + expert + .5, y + 7, topic)
            text(x + 414, y + 12, len(row["ids"]), ' text-anchor="end" fill="#006653" font-weight="600"')
    return "\n".join(parts + ["</svg>", ""])


def layout(items: list[str]) -> str:
    return items[0] + " × 3" if len(set(items)) == 1 else " / ".join(items)


def table(layers: list[dict]) -> str:
    lines = ["| GPU | Layer | Mix-128G | Mix-256G | ID |",
             "| ---: | ---: | --- | --- | --- |"]
    for row in layers:
        ids = ", ".join(map(str, row["ids"]))
        lines.append(f"| {row['gpu']} | {row['layer']} | {layout(row['base'])} | {layout(row['selected'])} | {ids} |")
    return "\n".join(lines)


def groups(layers: list[dict]) -> str:
    lines = []
    for key, label in (("ai", "AI"), ("security", "SEC"), ("field", "Code"), ("recurring", "Freq.")):
        ids = [f"L{row['layer']}/{i}" for row in layers for i in row[key]]
        lines.append(f"- **{label} · {len(ids)}** " + ", ".join(ids) + ".")
    return "\n".join(lines)


def replace(text: str, label: str, content: str) -> str:
    start, end = f"<!-- {label} -->\n", f"\n<!-- /{label} -->"
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"Check the {label} markers in the documentation")
    return text.split(start)[0] + start + content + end + text.split(end)[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the committed map without writing files")
    args = parser.parse_args()
    layers = read_layers()
    changes = {DOCS / "media/expert-map.svg": svg(layers)}
    for path in (DOCS / "EXPERTS.md", DOCS / "lang/ESPERTI.it.md"):
        text = replace(path.read_text(encoding="utf-8"), "layers", table(layers))
        changes[path] = replace(text, "groups", groups(layers))

    path = DOCS / "experts.html"
    data = ",\n".join(json.dumps(row, separators=(",", ":")) for row in layers)
    # Keep the viewer usable from disk, including when the browser blocks local fetches.
    block = '<script type="application/json" id="layers">\n[\n' + data + '\n]\n</script>'
    changes[path] = replace(path.read_text(encoding="utf-8"), "map", block)
    outdated = []
    for path, content in changes.items():
        if not path.is_file() or path.read_text(encoding="utf-8") != content:
            if args.check:
                outdated.append(path.name)
            else:
                path.write_text(content, encoding="utf-8")
    if outdated:
        raise SystemExit("Regenerate the expert map for " + ", ".join(outdated))


if __name__ == "__main__":
    main()
