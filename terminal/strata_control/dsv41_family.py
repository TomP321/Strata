"""strata_control/dsv41_family.py - DeepSeek-V4.1-Flash-1214-abliterated, Mix-128G, selected Mix-256G experts and MXFP8 Engram."""
from __future__ import annotations

ARCH = "deepseek41"
COMPONENT = "strata-dsv41"
MODEL_NAME = "DeepSeek-V4.1-Flash-1214-abliterated"
DEFAULT_BUILD = "Mix-128G"
MODEL_ID = "deepseek-v4.1-flash-1214-abliterated-mix-128g"
MODEL_FILE = f"{MODEL_NAME}-{DEFAULT_BUILD}-00001-of-00005.gguf"
MMPROJ_FILE = f"mmproj-{MODEL_NAME}-BF16.gguf"
DSPARK_FILE = "dspark/dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf"
ENGRAM_DIR = "engram-1214-mxfp8"
EXPERT_FILE = "experts-256g/d3a17a91566735b2357a2ecc07b22d66897ec7b0410d9c39a7c452909d9ef539.gguf"
VISION_CONFIG_KEY = "dsv41_mmproj"
LAYERS = 40
ROUTED_EXPERTS = 384
ACTIVE_EXPERTS = 6
DSPARK_LAYERS = 3
DSPARK_EXPERTS = 128
ENGRAM_LAYERS = (1, 14)
DEFAULT_CONTEXT = 1_048_576
MAX_OUTPUT_TOKENS = 393_216

# ---- Official 1214 control tokens & sampling ----
BOS_ID = 0
EOS_ID = 1
IMAGE_TOKEN_ID = 129264
IMAGE_TOKEN_STR = "<｜deepseek_image｜>"
END_TEXTS = ("<｜end▁of▁sentence｜>",)
SAMPLING_DEFAULTS = {
    "temperature": 1.0,
    "top_p": 1.0,
}
DEFAULT_THINKING = True
REASONING_LEVELS = ("none", "low", "medium", "high", "max")
DEFAULT_REASONING = "max"
REASONING_ALIASES = {
    "none": "none",
    "off": "none",
    "disabled": "none",
    "false": "none",
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "med": "medium",
    "high": "high",
    "xhigh": "max",
    "max": "max",
    "maximum": "max",
}


def reasoning_level(word: str | None) -> str:
    if word is None or word == "":
        return DEFAULT_REASONING
    return REASONING_ALIASES.get(str(word).strip().lower(), DEFAULT_REASONING)
