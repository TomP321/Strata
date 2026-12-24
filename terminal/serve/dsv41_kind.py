"""serve/dsv41_kind.py - the DeepSeek-V4.1-Flash-1214 engine and its direct-GGUF run config."""
from __future__ import annotations

import re
from pathlib import Path

from strata_control import dsv41_family as fam

ARCH = fam.ARCH
EXE_PREFIX = "strata-dsv41"
REFERENCE = f"component:{fam.COMPONENT}"
END_TEXTS = fam.END_TEXTS
MODEL_IDS = (fam.MODEL_ID,)
READY_WINDOW_S = 1800.0
REFUSED = {
    "logprobs": "logprobs: not supported by the DeepSeek-V4.1-Flash-1214 engine",
    "logit_bias": "logit_bias: not supported by the DeepSeek-V4.1-Flash-1214 engine",
}
NO_IMAGES_REPLY = "this DeepSeek-V4.1-Flash-1214 server was started without --mmproj, so it cannot read images"


def is_dsv41(cfg: dict | None) -> bool:
    return isinstance(cfg, dict) and cfg.get("arch") == ARCH and cfg.get("model_name") == fam.MODEL_ID


def is_dsv41_exe(exe) -> bool:
    return Path(str(exe or "")).name == EXE_PREFIX


def is_dsv41_model_path(path) -> bool:
    return Path(str(path or "")).name == fam.MODEL_FILE


def model_path(cfg: dict) -> Path | None:
    args = cfg.get("args") or []
    if "--model" in args and args.index("--model") + 1 < len(args):
        return Path(args[args.index("--model") + 1])
    return None


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """The two sides of the launch agree on the first shard, the Engram directory and the projector."""
    from strata_control import user_args

    model = model_path(cfg)
    if not is_dsv41(cfg) or not is_dsv41_model_path(model) or not is_dsv41_exe(exe or cfg.get("exe")):
        raise ValueError(f"Expected {fam.MODEL_NAME} {fam.DEFAULT_BUILD} and {EXE_PREFIX}")
    args = user_args.merge(cfg["args"], user_args.capture(cfg))
    expected = {
        "--model": str(model), "--engram": str(model.parent / "engram"),
        "--mmproj": str(model.parent / fam.MMPROJ_FILE), "--vision-mode": "gpu",
        "--gpus": "0,1", "--max-context": str(fam.DEFAULT_CONTEXT), "--experts": str(fam.ACTIVE_EXPERTS),
    }
    for key, value in expected.items():
        if args.count(key) != 1 or args[args.index(key) + 1:args.index(key) + 2] != [value]:
            raise ValueError(f"{fam.MODEL_NAME} needs {key} {value}")
    if cfg.get("mtp") is not False or cfg.get("drafting") != "off" or "--vision-resident" not in args:
        raise ValueError("This recipe keeps vision on the GPU and drafting off")
    if any(flag in args for flag in ("--dspark", "--dspark-gguf", "--pack", "--vision", "--vision-lazy")):
        raise ValueError("Use the companions in the 1214 run config")
    return args + ["--dspark", "off"]


def refuse(engine, req: dict) -> None:
    if getattr(engine, "dsv41_engine", False) is not True:
        return
    from serve.server_parts.core import top_logprobs
    if top_logprobs(req) is not None:
        raise ValueError(REFUSED["logprobs"])
    if req.get("logit_bias"):
        raise ValueError(REFUSED["logit_bias"])


def end_ids(tokenizer) -> set[int]:
    ids = {fam.EOS_ID}
    for text in END_TEXTS:
        got = tokenizer.encode(text, parse_special=True)
        if len(got) == 1:
            ids.add(int(got[0]))
    return ids


def default_effort(cfg: dict | None) -> str:
    word = (cfg or {}).get("reasoning_effort")
    return fam.reasoning_level(word)


def layer_stages(log_text: str) -> list[dict]:
    """Report only a complete, non-overlapping trunk from the final CUDA summary."""
    rows = []
    in_report = False
    for line in log_text.splitlines():
        if line.startswith("ds4: CUDA") and " layers [" in line:
            if not in_report:
                rows.clear()
            rows.append(line)
            in_report = True
        else:
            in_report = False
    if not 2 <= len(rows) <= 16:
        return []
    stages, devices = [], set()
    next_layer = 0
    for i, row in enumerate(rows):
        m = re.match(r"ds4: CUDA([0-9]{1,2}) layers \[([0-9]{1,2}), ([0-9]{1,2})\]( \+ head)?: weights ", row)
        if not m:
            return []
        device, first, last = map(int, m.groups()[:3])
        if device > 15 or device in devices or first != next_layer or last < first or last >= fam.LAYERS:
            return []
        if bool(m[4]) != (i == len(rows) - 1):
            return []
        devices.add(device)
        stages.append({"stage": i, "layer_start": first, "layer_end": last, "engine_ordinal": device})
        next_layer = last + 1
    return stages if next_layer == fam.LAYERS else []
