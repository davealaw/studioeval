"""Default parity and explicit overrides without changing native configuration."""

import json

import pytest

from config.comm_config import DEFAULT_CONFIG as NATIVE_DEFAULT_CONFIG
from config.comm_config import get_comm_config
from config.openai_config import load_openai_config


def test_defaults_match_portable_native_settings_and_are_independent():
    native = get_comm_config()
    config = load_openai_config()
    params = NATIVE_DEFAULT_CONFIG["GENERATION_PARAMS"]
    assert config == {
        "timeout": NATIVE_DEFAULT_CONFIG["timeout"],
        "OPENAI_GENERATION_PARAMS": {
            "temperature": params["temperature"],
            "top_p": params["topPSampling"],
            "max_tokens": params["maxTokens"],
        },
    }
    config["OPENAI_GENERATION_PARAMS"]["max_tokens"] = 1
    assert load_openai_config()["OPENAI_GENERATION_PARAMS"]["max_tokens"] == 2000
    assert get_comm_config() == native


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({}, {"temperature": 0.0, "top_p": 1.0, "max_tokens": 2000}),
        ({"max_tokens": 4000}, {"temperature": 0.0, "top_p": 1.0, "max_tokens": 4000}),
        ({"temperature": 0.5}, {"temperature": 0.5, "top_p": 1.0, "max_tokens": 2000}),
        (
            {"max_completion_tokens": 3000},
            {"temperature": 0.0, "top_p": 1.0, "max_completion_tokens": 3000},
        ),
        ({"temperature": None, "top_p": None, "max_tokens": None}, {}),
        ({"max_completion_tokens": None}, {"temperature": 0.0, "top_p": 1.0}),
        (
            {"top_p": 0.9, "top_k": 1},
            {"temperature": 0.0, "top_p": 0.9, "max_tokens": 2000, "top_k": 1},
        ),
    ],
)
def test_overrides_merge_without_changing_native(tmp_path, overrides, expected):
    native = get_comm_config()
    path = tmp_path / "communication.json"
    path.write_text(json.dumps({"timeout": 600, "OPENAI_GENERATION_PARAMS": overrides}))
    assert load_openai_config(str(path)) == {
        "timeout": 600,
        "OPENAI_GENERATION_PARAMS": expected,
    }
    assert get_comm_config() == native


def test_timeout_only_keeps_generation_defaults(tmp_path):
    path = tmp_path / "communication.json"
    path.write_text('{"timeout": 600}')
    assert load_openai_config(str(path)) == {**load_openai_config(), "timeout": 600}


def test_native_generation_params_are_rejected_with_guidance(tmp_path):
    path = tmp_path / "communication.json"
    path.write_text(
        json.dumps({"timeout": 120, "GENERATION_PARAMS": {"maxTokens": 8000}})
    )
    with pytest.raises(ValueError, match="use OPENAI_GENERATION_PARAMS"):
        load_openai_config(str(path))


def test_unknown_top_level_keys_are_rejected(tmp_path):
    path = tmp_path / "communication.json"
    path.write_text(json.dumps({"timeout": 120, "SYSTEM_PROMPT": "x", "extra": 1}))
    with pytest.raises(ValueError, match="SYSTEM_PROMPT, extra"):
        load_openai_config(str(path))


def test_long_timeout_example_is_timeout_only():
    config = load_openai_config("examples/communications_openai_long_timeout.json")
    assert config == {**load_openai_config(), "timeout": 600}
