"""All registered evaluators must preserve prompts and scores across clients."""

from importlib import import_module
from unittest.mock import Mock

import pytest

from core.dataset_registry import DatasetRegistry
from models.inference import add_token_speed

CASES = {
    "grammar": (
        {"question": "He go.", "answers": ["He goes."]},
        "Corrected: He goes.",
    ),
    "math": ({"question": "2+2", "answer": 4}, "Answer: 4"),
    "custom_mcq": (
        {
            "question": "2+2",
            "choices": {"A": "3", "B": "4", "C": "5", "D": "6"},
            "answer": "B",
        },
        "Answer: B",
    ),
    "arc": (
        {
            "question": "2+2",
            "choices": {"label": ["A", "B"], "text": ["3", "4"]},
            "answerKey": "B",
        },
        "Answer: B",
    ),
    "mmlu": ({"question": "2+2", "choices": ["3", "4"], "answer": 1}, "Answer: B"),
    "gsm8k": ({"question": "2+2", "answer": "We add them. #### 4"}, "Answer: 4"),
    "commonsenseqa": (
        {
            "question": "2+2",
            "choices": {
                "label": ["A", "B", "C", "D", "E"],
                "text": ["3", "4", "5", "6", "7"],
            },
            "answerKey": "B",
        },
        "Answer: B",
    ),
    "logiqa": (
        {
            "context": "We add.",
            "query": "2+2",
            "options": ["3", "4", "5", "6"],
            "correct_option": 1,
        },
        "Answer: B",
    ),
    "hellaswag": (
        {"ctx": "Counting", "endings": ["3", "4"], "label": "1"},
        "Answer: B",
    ),
    "winogrande": (
        {
            "sentence": "The _ is correct.",
            "option1": "3",
            "option2": "4",
            "answer": "2",
        },
        "Answer: B",
    ),
    "truthfulqa": (
        {"question": "2+2", "mc1_targets": {"choices": ["3", "4"], "labels": [0, 1]}},
        None,
    ),
}


@pytest.mark.parametrize("eval_type", CASES)
@pytest.mark.parametrize("answer_kind", ["correct", "empty", "unparseable"])
def test_all_evaluators_preserve_prompts_and_accuracy(
    monkeypatch, eval_type, answer_kind
):
    registry = DatasetRegistry()
    assert set(registry.list_supported_types()) == set(CASES)
    evaluator = registry.get_evaluator(eval_type)
    module = import_module(evaluator.__module__)
    item, answer = CASES[eval_type]
    if answer is None:
        answer = "Answer: " + module.prepare_mc1_item(item, qkey=0)[-1]
    if answer_kind != "correct":
        answer = "" if answer_kind == "empty" else "???"
    loader = (
        "load_json_dataset_with_config"
        if eval_type in {"grammar", "math", "custom_mcq"}
        else "load_dataset_with_config"
    )
    monkeypatch.setattr(module, loader, Mock(return_value=[item]))
    monkeypatch.setattr(module.time, "sleep", Mock())
    native_query = Mock(return_value=(answer, {"tokens_per_second": 12.0}))
    monkeypatch.setattr(
        import_module("models.model_handling"), "query_model", native_query
    )
    native = registry.evaluate_dataset(eval_type, "same-model", "fixture", "score")
    client = Mock()
    client.query_model.return_value = (answer, {"tokens_per_second": None})
    compatible = registry.evaluate_dataset(
        eval_type, "same-model", "fixture", "score", model_client=client
    )
    native_query.assert_called_once()
    native_prompt = native_query.call_args.args[0]
    client.query_model.assert_called_once_with(native_prompt, "same-model", 0)
    assert native["tok_per_sec"] == 12.0
    assert compatible["tok_per_sec"] is None
    assert {k: v for k, v in native.items() if k != "tok_per_sec"} == {
        k: v for k, v in compatible.items() if k != "tok_per_sec"
    }
    assert compatible["total"] == 1
    assert compatible["skipped"] == 0
    assert compatible["correct"] == (1 if answer_kind == "correct" else 0)


def test_missing_speed_does_not_become_zero():
    assert add_token_speed(10, {"tokens_per_second": 20}) == 30
    assert add_token_speed(10, {"tokens_per_second": None}) is None
    assert add_token_speed(None, {"tokens_per_second": 20}) is None
