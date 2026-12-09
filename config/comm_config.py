import json
import logging
import math
from copy import deepcopy
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: dict[str, Any] = {
    "timeout": 600,  # seconds
    "GENERATION_PARAMS": {
        "temperature": 0.0,
        "topPSampling": 1.0,
        "topKSampling": 1,  # Greedy decoding; Splash requires an integer from 1 to 32.
        "repeatPenalty": 1.00,
        "maxTokens": 8192,  # room for reasoning models; LM Studio default 512
    },
}

# Top-level keys understood here. OPENAI_GENERATION_PARAMS belongs to
# compatible mode and may share a file with the native settings.
KNOWN_KEYS = {
    "timeout",
    "GENERATION_PARAMS",
    "SYSTEM_PROMPT",
    "OPENAI_GENERATION_PARAMS",
}

_config: dict[str, Any] = deepcopy(DEFAULT_CONFIG)


def _is_number(value: Any) -> bool:
    """A real int or float; booleans are not accepted as numbers."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _validate(cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate and coerce types; fallback to defaults with warnings when invalid."""
    out = deepcopy(DEFAULT_CONFIG)

    unknown = sorted(set(cfg) - KNOWN_KEYS)
    if unknown:
        logger.warning(
            "Ignoring unknown comm config key(s): %s. Known keys: %s.",
            ", ".join(unknown),
            ", ".join(sorted(KNOWN_KEYS)),
        )

    # timeout
    timeout = cfg.get("timeout", out["timeout"])
    if not _is_number(timeout):
        logger.warning("Invalid timeout in comm config; using default.")
    elif timeout <= 0:
        logger.warning("Non-positive timeout in comm config; using default.")
    else:
        out["timeout"] = timeout

    # SYSTEM_PROMPT (optional; the model handler has its own default)
    if "SYSTEM_PROMPT" in cfg:
        prompt = cfg["SYSTEM_PROMPT"]
        if isinstance(prompt, str) and prompt.strip():
            out["SYSTEM_PROMPT"] = prompt
        else:
            logger.warning(
                "SYSTEM_PROMPT must be a non-empty string; using the default."
            )

    # GENERATION_PARAMS
    gen = cfg.get("GENERATION_PARAMS", {})
    if not isinstance(gen, dict):
        logger.warning("GENERATION_PARAMS must be an object; using defaults.")
    else:
        merged = deepcopy(out["GENERATION_PARAMS"])
        for k, v in gen.items():
            if k not in merged:
                # Unknown keys are allowed (forward-compat) but warn once.
                logger.debug(f"GENERATION_PARAMS: unknown key '{k}' will be included.")
                merged[k] = v
                continue
            # Basic numeric validation for known fields
            if _is_number(v):
                merged[k] = v
            else:
                logger.warning(
                    f"GENERATION_PARAMS['{k}'] must be numeric; keeping default."
                )
        out["GENERATION_PARAMS"] = merged

    return out


def load_comm_config(path: str) -> None:
    """
    Load communication config from JSON file, merge with defaults, and validate.
    Safe to call multiple times; last successful load wins.
    """
    global _config
    try:
        with open(path) as f:
            raw = json.load(f)
        _config = _validate(raw)
        logger.info(f"Loaded communication config from {path}.")
    except FileNotFoundError:
        logger.warning(f"Communication config not found at '{path}'. Using defaults.")
        _config = deepcopy(DEFAULT_CONFIG)
    except json.JSONDecodeError as e:
        logger.warning(
            f"Invalid JSON in communication config '{path}': {e}. Using defaults."
        )
        _config = deepcopy(DEFAULT_CONFIG)
    except (OSError, TypeError, ValueError) as e:
        logger.warning(
            f"Failed to load communication config '{path}': {e}. Using defaults."
        )
        _config = deepcopy(DEFAULT_CONFIG)


def get_comm_config() -> dict[str, Any]:
    """Return the effective, validated config (defaults if not loaded)."""
    return deepcopy(_config)
