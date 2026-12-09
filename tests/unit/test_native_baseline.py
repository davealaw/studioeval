"""Freeze native SDK requests, lifecycle, selection, and legacy report behavior."""

import csv
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from config.comm_config import DEFAULT_CONFIG
from core.evaluator import EvaluationOrchestrator
from core.model_manager import ModelManager
from models import model_handling


@pytest.mark.parametrize(
    "content,stop_reason", [(" Answer: B \n", "eos"), ("", "maxPredictedTokensReached")]
)
def test_native_request_and_statistics(monkeypatch, content, stop_reason):
    sdk = Mock()
    sdk.llm.return_value.respond.return_value = SimpleNamespace(
        content=content,
        structured=False,
        stats=SimpleNamespace(
            tokens_per_second=12.5,
            prompt_tokens_count=10,
            predicted_tokens_count=2,
            total_tokens_count=12,
            stop_reason=stop_reason,
        ),
    )
    monkeypatch.setattr(model_handling, "lmstudio", sdk)
    monkeypatch.setattr(model_handling, "get_comm_config", lambda: DEFAULT_CONFIG)
    answer, stats = model_handling.query_model("Question", "native-model", 3)
    sdk.llm.assert_called_once_with("native-model")
    sdk.Chat.assert_called_once_with("You are a helpful assistant.")
    sdk.Chat.return_value.add_user_message.assert_called_once_with("Question")
    sdk.llm.return_value.respond.assert_called_once_with(
        sdk.Chat.return_value, config=DEFAULT_CONFIG["GENERATION_PARAMS"]
    )
    assert answer == content.strip()
    assert stats == {
        "tokens_per_second": 12.5,
        "prompt_tokens": 10,
        "completion_tokens": 2,
        "total_tokens": 12,
        "stop_reason": stop_reason,
        "structured": False,
    }


def test_native_sdk_lifecycle_and_error_contract(monkeypatch):
    sdk = Mock()
    monkeypatch.setattr(model_handling, "lmstudio", sdk)
    assert model_handling.is_lm_studio_server_running()
    model_handling.load_model("native-model")
    target, other = Mock(identifier="native-model"), Mock(identifier="other")
    other.get_info.return_value.model_key = "other"
    sdk.list_loaded_models.return_value = [other, target]
    model_handling.unload_model("native-model")
    assert sdk.llm.call_args_list == [call("native-model")]
    assert sdk.list_loaded_models.call_args_list[-1] == call("llm")
    target.unload.assert_called_once_with()
    other.unload.assert_not_called()
    sdk.llm.side_effect = OSError("offline")
    answer, stats = model_handling.query_model("Question", "native-model")
    assert answer == ""
    assert stats["stop_reason"] == "error"
    assert stats["tokens_per_second"] == 0.0


def test_unload_matches_model_key_and_skips_missing(monkeypatch, caplog):
    sdk = Mock()
    monkeypatch.setattr(model_handling, "lmstudio", sdk)
    by_key = Mock(identifier="native-model:2")
    by_key.get_info.return_value.model_key = "native-model"
    sdk.list_loaded_models.return_value = [by_key]
    model_handling.unload_model("native-model")
    by_key.unload.assert_called_once_with()

    sdk.list_loaded_models.return_value = []
    model_handling.unload_model("native-model")
    assert "is not loaded; nothing to unload" in caplog.text
    sdk.llm.assert_not_called()  # never loads a model just to unload it


def test_native_selection_precedence():
    client = Mock()
    manager = ModelManager(client)
    assert manager.resolve_models(model="chosen", all_models=True) == ["chosen"]
    client.list_models.assert_not_called()
    client.list_models.return_value = ["a", "b"]
    assert manager.resolve_models(model_filter="a", model_set=["b"]) == ["a"]
    assert manager.resolve_models(model_set=["missing", "b"]) == ["b"]
    client.list_models_with_arch.return_value = {"a": "qwen3", "b": "llama"}
    assert manager.resolve_models(model_arch="qwen*") == ["a"]


def test_native_report_and_lifecycle_baseline(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    manager = Mock()
    orchestrator = EvaluationOrchestrator(manager)
    rows = [
        {
            "dataset": "one",
            "correct": 1,
            "total": 2,
            "skipped": 0,
            "accuracy": 50.0,
            "tok_per_sec": 10.0,
        },
        {
            "dataset": "two",
            "correct": 3,
            "total": 3,
            "skipped": 1,
            "accuracy": 100.0,
            "tok_per_sec": 20.0,
        },
    ]
    monkeypatch.setattr(
        orchestrator, "_evaluate_single_dataset", Mock(side_effect=rows)
    )
    monkeypatch.setattr("core.evaluator.time.time", Mock(side_effect=[100, 105, 105]))
    monkeypatch.setattr("core.evaluator.time.sleep", Mock())
    orchestrator._evaluate_single_model("native-model", [{}, {}], raw_duration=True)
    assert manager.method_calls == [
        call.load_model("native-model"),
        call.unload_model("native-model"),
    ]
    with open("model_accuracy_summary.csv") as f:
        assert list(csv.DictReader(f)) == [
            {
                "model": "native-model",
                "one": "50.0",
                "two": "100.0",
                "overall": "80.0",
                "time": "5.00s",
                "tokens": "15.0",
                "counts": '{"one": [1, 2], "two": [3, 3]}',
            }
        ]
    with open("evaluation_summary.csv") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == [
            "model",
            "dataset",
            "correct",
            "total",
            "skipped",
            "accuracy",
            "tok_per_sec",
        ]
        assert [r["tok_per_sec"] for r in reader] == ["10.0", "20.0"]


def _row(name, speed):
    return {
        "dataset": name,
        "correct": 1,
        "total": 2,
        "skipped": 0,
        "accuracy": 50.0,
        "tok_per_sec": speed,
    }


@pytest.mark.parametrize(
    "speeds,expected_tokens,expected_log",
    [
        ([10.0, None], "10.0", "10.00"),
        ([None, None], "", "N/A"),
    ],
)
def test_native_missing_speed_keeps_results_and_unloads(
    monkeypatch, tmp_path, caplog, speeds, expected_tokens, expected_log
):
    """An SDK response without tokens_per_second must not abort the batch."""
    monkeypatch.chdir(tmp_path)
    manager = Mock()
    orchestrator = EvaluationOrchestrator(manager)
    rows = [_row(f"d{i}", speed) for i, speed in enumerate(speeds)]
    monkeypatch.setattr(
        orchestrator, "_evaluate_single_dataset", Mock(side_effect=rows)
    )
    monkeypatch.setattr("core.evaluator.time.sleep", Mock())
    with caplog.at_level("INFO"):
        orchestrator._evaluate_single_model("native-model", [{}, {}])
    assert manager.method_calls[-1] == call.unload_model("native-model")
    with open("model_accuracy_summary.csv") as f:
        (summary,) = list(csv.DictReader(f))
    assert summary["d0"] == summary["d1"] == "50.0"
    assert summary["tokens"] == expected_tokens
    assert f"tokens per second: {expected_log}" in caplog.text
    assert "average response tokens/sec: N/A" in caplog.text
