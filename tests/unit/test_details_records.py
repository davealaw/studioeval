"""Every evaluator writes one shared-format record per question with
--save-details, nothing without it, and warns about truncated answers."""

import json
import logging
from importlib import import_module
from unittest.mock import Mock

import pytest

from core.dataset_registry import DatasetRegistry
from tests.unit.test_inference_routing import CASES
from utils import details_writer

RECORD_KEYS = {
    "index",
    "id",
    "question",
    "prompt",
    "expected",
    "raw_output",
    "extracted",
    "correct",
    "stop_reason",
    "completion_tokens",
}


def _run(monkeypatch, eval_type, stats):
    registry = DatasetRegistry()
    module = import_module(registry.get_evaluator(eval_type).__module__)
    item, answer = CASES[eval_type]
    if answer is None:
        answer = "Answer: " + module.prepare_mc1_item(item, qkey=0)[-1]
    loader = (
        "load_json_dataset_with_config"
        if eval_type in {"grammar", "math", "custom_mcq"}
        else "load_dataset_with_config"
    )
    monkeypatch.setattr(module, loader, Mock(return_value=[item]))
    monkeypatch.setattr(module.time, "sleep", Mock())
    client = Mock()
    client.query_model.return_value = (answer, stats)
    result = registry.evaluate_dataset(
        eval_type, "model/x", "fixture", f"ds_{eval_type}", model_client=client
    )
    return result, client.query_model.call_args.args[0], answer


@pytest.mark.parametrize("eval_type", CASES)
def test_records_written_with_save_details(monkeypatch, tmp_path, eval_type):
    details_writer.set_save_details(True)
    stats = {"stop_reason": "eosFound", "completion_tokens": 3}
    result, prompt, answer = _run(monkeypatch, eval_type, stats)
    assert result["correct"] == 1

    (path,) = (tmp_path / "details" / f"ds_{eval_type}").glob("model_x-*.jsonl")
    (record,) = [json.loads(line) for line in path.read_text().splitlines()]
    assert set(record) == RECORD_KEYS
    assert record["prompt"] == prompt
    assert record["raw_output"] == answer
    assert record["correct"] is True
    assert record["extracted"] not in (None, "")
    assert (record["stop_reason"], record["completion_tokens"]) == ("eosFound", 3)


@pytest.mark.parametrize("eval_type", CASES)
def test_nothing_written_by_default(monkeypatch, tmp_path, eval_type):
    _run(monkeypatch, eval_type, {})
    assert not (tmp_path / "details").exists()


@pytest.mark.parametrize("eval_type", CASES)
def test_truncated_answers_are_reported(monkeypatch, caplog, eval_type):
    with caplog.at_level(logging.WARNING):
        _run(monkeypatch, eval_type, {"stop_reason": "length"})
    assert f"ds_{eval_type}: 1 answer(s) cut off at the token limit" in caplog.text
