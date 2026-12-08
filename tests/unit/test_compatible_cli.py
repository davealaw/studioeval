"""Generic validation is opt-in and failures produce a nonzero exit status."""

import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

import studioeval
from core.compatible_evaluator import default_output_dir

BASE = [
    "studioeval",
    "--backend",
    "openai-compatible",
    "--base-url",
    "http://localhost:11434/v1",
    "--output-dir",
    "results",
    "--model",
    "model",
]


@pytest.mark.parametrize(
    "args",
    [
        ["--all"],
        ["--model-filter", "*"],
        ["--model-arch", "qwen*"],
        ["--base-url", ""],
        ["--output-dir", ""],
    ],
)
def test_generic_flags_fail_before_requests(monkeypatch, args):
    run = Mock()
    monkeypatch.setattr("core.compatible_evaluator.run_compatible_evaluation", run)
    monkeypatch.setattr(sys, "argv", BASE + args)
    with pytest.raises(SystemExit) as error:
        studioeval.main()
    assert error.value.code == 2
    run.assert_not_called()


def test_native_cannot_silently_ignore_connection_options(monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["studioeval", "--base-url", "http://localhost/v1"]
    )
    with pytest.raises(SystemExit) as error:
        studioeval.main()
    assert error.value.code == 2


@pytest.mark.parametrize(
    "outcome", [True, False, OSError("disk full"), ValueError("invalid")]
)
def test_cli_propagates_run_status(monkeypatch, outcome):
    run = (
        Mock(side_effect=outcome)
        if isinstance(outcome, Exception)
        else Mock(return_value=outcome)
    )
    monkeypatch.setattr("core.compatible_evaluator.run_compatible_evaluation", run)
    monkeypatch.setattr(sys, "argv", BASE)
    if outcome is True:
        studioeval.main()
    else:
        with pytest.raises(SystemExit) as error:
            studioeval.main()
        assert error.value.code == 1
    assert run.call_args.args[1] == ["model"]
    assert run.call_args.args[0].config["OPENAI_GENERATION_PARAMS"] == {
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 2000,
    }


@pytest.mark.parametrize("flag,expected", [([], False), (["--save-details"], True)])
def test_save_details_flag(monkeypatch, flag, expected):
    from utils import details_writer

    monkeypatch.setattr(
        "core.compatible_evaluator.run_compatible_evaluation", Mock(return_value=True)
    )
    monkeypatch.setattr(sys, "argv", BASE + flag)
    studioeval.main()
    assert details_writer._save_details is expected


def test_output_dir_defaults_to_endpoint_folder(monkeypatch):
    run = Mock(return_value=True)
    monkeypatch.setattr("core.compatible_evaluator.run_compatible_evaluation", run)
    without_output = [a for a in BASE if a not in ("--output-dir", "results")]
    monkeypatch.setattr(sys, "argv", without_output)
    studioeval.main()
    assert run.call_args.args[2] == str(
        Path("results", "openai-compatible", "localhost-11434-v1")
    )


@pytest.mark.parametrize(
    "url,expected",
    [
        ("http://localhost:11434/v1", "localhost-11434-v1"),
        ("http://localhost:11434/v1/", "localhost-11434-v1"),
        ("https://Example.com/api/v1", "example.com-443-api-v1"),
        ("http://127.0.0.1:8080", "127.0.0.1-8080"),
        ("http://[::1]:1234/v1", "__1-1234-v1"),
        ("http://host/../v1", "host-80-v1"),
        ("http://host/a%20b", "host-80-a_20b"),
    ],
)
def test_default_output_dir_names(url, expected):
    assert default_output_dir(url) == Path("results", "openai-compatible", expected)


def test_bad_config_does_not_fall_back_to_defaults(monkeypatch, tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"timeout": -1}))
    run = Mock()
    monkeypatch.setattr("core.compatible_evaluator.run_compatible_evaluation", run)
    monkeypatch.setattr(sys, "argv", [*BASE, "--comm-config", str(path)])
    with pytest.raises(SystemExit) as error:
        studioeval.main()
    assert error.value.code == 1
    run.assert_not_called()
