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
REFUSED_FLAGS = ("--dspark", "--engram", "--pack", "--vision", "--vision-lazy")
DSPARK_MARKERS = ("ds4: DSpark experts (", "dspark=yes")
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


def check_flags(args: list[str]) -> None:
    """Each flag appears once and no other companion is named. --name=value counts as --name."""
    names = [arg.split("=", 1)[0] for arg in args if arg.startswith("--")]
    for name in names:
        if names.count(name) > 1:
            raise ValueError(f"Use {name} once in the 1214 run config")
        if name in REFUSED_FLAGS:
            raise ValueError("Use the companions in the 1214 run config")


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """The engine and the Terminal agree on every file that belongs to the recipe."""
    from strata_control import user_args

    model = model_path(cfg)
    if not is_dsv41(cfg) or not is_dsv41_model_path(model) or not is_dsv41_exe(exe or cfg.get("exe")):
        raise ValueError(f"Expected {fam.MODEL_NAME} {fam.DEFAULT_BUILD} and {EXE_PREFIX}")
    check_flags([*cfg["args"], *(cfg.get("user_args") or [])])
    args = user_args.merge(cfg["args"], user_args.capture(cfg))
    check_flags(args)
    dspark = str(model.parent / fam.DSPARK_FILE)
    expected = {
        "--model": str(model), "--dspark-gguf": dspark,
        "--mmproj": str(model.parent / fam.MMPROJ_FILE), "--vision-mode": "gpu",
        "--gpus": "0,1", "--max-context": str(fam.DEFAULT_CONTEXT), "--experts": str(fam.ACTIVE_EXPERTS),
    }
    for key, value in expected.items():
        if args.count(key) != 1 or args[args.index(key) + 1:args.index(key) + 2] != [value]:
            raise ValueError(f"{fam.MODEL_NAME} needs {key} {value}")
    if cfg.get("mtp") is not True or cfg.get("drafting") != "auto" or cfg.get("dsv41_dspark") != dspark:
        raise ValueError(f"This recipe keeps MTP on with {dspark}")
    if "--vision-resident" not in args:
        raise ValueError("This recipe keeps vision on the GPU")
    engram = str(model.parent / fam.ENGRAM_DIR)
    experts = str(model.parent / fam.EXPERT_FILE)
    env = cfg.get("env") or {}
    if cfg.get("dsv41_engram") != engram or env.get("DS4_EXPERT_OVERLAY") != experts or "DS4_EXPERT_TRACE" in env:
        raise ValueError("This recipe needs the original MXFP8 Engram tables and the selected Mix-256G experts")
    # Keep the companion path out of user_args. Its source is the recipe, as for the projector.
    return [*args, "--engram", engram]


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


def dspark_active(args: list[str], log_text: str) -> bool:
    """Direct GGUF uses --dspark-gguf. An explicit off still wins over a loaded sidecar."""
    if "DSpark not loaded:" in log_text or "dspark=no" in log_text:
        return False
    for key, value in zip(args, args[1:]):
        if key == "--dspark" and value in ("none", "off"):
            return False
    return "--dspark-gguf" in args and any(marker in log_text for marker in DSPARK_MARKERS)


def _cuda_rows(log_text: str) -> list[str]:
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
    return rows


def dspark_slots(log_text: str, info: dict) -> int | None:
    """Some builds subtract the drafter's CPU experts from the trunk's slot count."""
    rows = _cuda_rows(log_text)
    if not rows or len(layer_stages(log_text)) != len(rows):
        return None
    counts = [re.search(r"\((\d+) of (\d+) in VRAM\)", row) for row in rows]
    if not all(counts):
        return None
    slots, total = 0, 0
    for m in counts:
        if m is None or int(m[1]) > int(m[2]):
            return None
        slots += int(m[1])
        total += int(m[2])
    if (total == fam.LAYERS * fam.ROUTED_EXPERTS + fam.DSPARK_LAYERS * fam.DSPARK_EXPERTS
            and info.get("cpu_experts") == total - slots
            and info.get("expert_slots") == slots - fam.DSPARK_LAYERS * fam.DSPARK_EXPERTS):
        return slots
    return None


def layer_stages(log_text: str) -> list[dict]:
    """Report only a complete, non-overlapping trunk from the final CUDA summary."""
    rows = _cuda_rows(log_text)
    if not 2 <= len(rows) <= 16:
        return []
    matches = [re.match(r"ds4: CUDA([0-9]{1,2}) layers \[([0-9]{1,2}), ([0-9]{1,2})\]( \+ head)?: weights ", row)
               for row in rows]
    if not all(matches):
        return []
    # DSpark blocks 40 to 42 sit on the first GPU and stretch its printed range to 42.
    # Its trunk ends where the next GPU starts.
    drafted = int(matches[0][3]) == fam.LAYERS + fam.DSPARK_LAYERS - 1
    if drafted and not any(marker in log_text for marker in DSPARK_MARKERS):
        return []
    stages, devices = [], set()
    next_layer = 0
    for i, (row, m) in enumerate(zip(rows, matches)):
        device, first, last = map(int, m.groups()[:3])
        extra = 0
        if drafted and i == 0:
            last = int(matches[1][2]) - 1
            extra = fam.DSPARK_LAYERS * fam.DSPARK_EXPERTS
        if device > 15 or device in devices or first != next_layer or last < first or last >= fam.LAYERS:
            return []
        if bool(m[4]) != (i == len(rows) - 1):
            return []
        # CUDA0 counts 20 * 384 trunk and 3 * 128 draft experts (8064). CUDA1 counts 20 * 384 (7680).
        total = (last - first + 1) * fam.ROUTED_EXPERTS + extra
        count = re.search(r"\(([0-9]{1,5}) of ([0-9]{1,5}) in VRAM\)", row)
        if (drafted and not count) or (count and (int(count[2]) != total or int(count[1]) > total)):
            return []
        devices.add(device)
        stages.append({"stage": i, "layer_start": first, "layer_end": last, "engine_ordinal": device})
        next_layer = last + 1
    return stages if next_layer == fam.LAYERS else []
