"""strata_control/dsv41_family.py - DeepSeek-V4.1-Flash-1214, direct GSQ-RCO GGUF and its two companions."""
from __future__ import annotations

ARCH = "deepseek41"
COMPONENT = "strata-dsv41"
MODEL_NAME = "DeepSeek-V4.1-Flash-1214"
DEFAULT_BUILD = "GSQ-RCO-IQ2_XXS"
MODEL_ID = "deepseek-v4.1-flash-gsq-rco-iq2_xxs"
MODEL_FILE = f"{MODEL_NAME}-{DEFAULT_BUILD}-00001-of-00005.gguf"
MMPROJ_FILE = f"mmproj-{MODEL_NAME}-BF16.gguf"
VISION_CONFIG_KEY = "dsv41_mmproj"
LAYERS = 40
ROUTED_EXPERTS = 384
ACTIVE_EXPERTS = 6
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
