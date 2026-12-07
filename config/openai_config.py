"""Strict HTTP configuration with portable native benchmark defaults."""

import json
import math
from pathlib import Path
from typing import Any, Optional

from config.comm_config import DEFAULT_CONFIG as NATIVE_DEFAULT_CONFIG

DEFAULT_CONFIG: dict[str, Any] = {
    "timeout": NATIVE_DEFAULT_CONFIG["timeout"],
    "OPENAI_GENERATION_PARAMS": {
        "temperature": NATIVE_DEFAULT_CONFIG["GENERATION_PARAMS"]["temperature"],
        "top_p": NATIVE_DEFAULT_CONFIG["GENERATION_PARAMS"]["topPSampling"],
        "max_tokens": NATIVE_DEFAULT_CONFIG["GENERATION_PARAMS"]["maxTokens"],
    },
}


def load_openai_config(path: Optional[str] = None) -> dict[str, Any]:
    raw = json.loads(Path(path).read_text()) if path else {}
    if not isinstance(raw, dict):
        raise ValueError("Communication config must be a JSON object")
    # A shared file may hold both blocks; a native-only file would otherwise
    # silently run with compatible defaults instead of the user's settings.
    if "GENERATION_PARAMS" in raw and "OPENAI_GENERATION_PARAMS" not in raw:
        raise ValueError(
            "GENERATION_PARAMS is LM Studio-only; "
            "use OPENAI_GENERATION_PARAMS in compatible mode"
        )
    allowed = {"timeout", "GENERATION_PARAMS", "OPENAI_GENERATION_PARAMS"}
    unknown = sorted(raw.keys() - allowed)
    if unknown:
        raise ValueError(
            "Unsupported communication config key(s): " + ", ".join(unknown)
        )
    timeout = raw.get("timeout", DEFAULT_CONFIG["timeout"])
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("timeout must be a finite positive number")
    params = raw.get("OPENAI_GENERATION_PARAMS", {})
    if not isinstance(params, dict):
        raise ValueError("OPENAI_GENERATION_PARAMS must be an object")
    if {"model", "messages", "stream", "n"} & params.keys():
        raise ValueError(
            "Generation parameters cannot override model, messages, stream, or n"
        )
    if "max_tokens" in params and "max_completion_tokens" in params:
        raise ValueError("Specify only one token-limit parameter")
    overrides = params
    params = {**DEFAULT_CONFIG["OPENAI_GENERATION_PARAMS"], **overrides}
    if "max_completion_tokens" in overrides:
        del params["max_tokens"]
    # Explicit null omits unsupported defaults instead of silently retrying.
    params = {key: value for key, value in params.items() if value is not None}
    try:
        json.dumps(params, allow_nan=False)
    except ValueError as e:
        raise ValueError("Generation parameters must contain finite JSON values") from e
    return {"timeout": timeout, "OPENAI_GENERATION_PARAMS": params}
