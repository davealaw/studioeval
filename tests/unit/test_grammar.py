"""Grammar scoring, dataset integrity, and per-question details."""

import json
import logging
from pathlib import Path
from unittest.mock import patch

import pytest
from hypothesis import given
from hypothesis import strategies as st

from eval_datasets.custom import grammar
from eval_datasets.custom.grammar import evaluate_grammar_dataset
from utils import details_writer
from utils.grammar_scoring import extract_answer, is_accepted_any, normalize_answer

DATASET_PATH = Path("eval_datasets/custom/data/grammar_dataset.jsonl")
ANSWER = ["He goes to the store every day."]


@pytest.mark.parametrize(
    "output",
    [
        "He goes to the store every day.",
        "Corrected: He goes to the store every day.",
        'Corrected: "He goes to the store every day."',
        "Corrected: **He goes to the store every day.**",
        "Corrected: `He goes to the store every day.`",
        "Corrected:\n```\nHe goes to the store every day.\n```",
        "Corrected: He goes to the store every day",
        "Corrected: He goes to  the store every day.",
        "Corrected: He goes to the store every day.\n\nI fixed the verb.",
        "<think>Agreement. Corrected: maybe</think>\nHe goes to the store every day.",
        "reasoning text</think>\nCorrected: He goes to the store every day.",
        "Corrected: He goes to the store every day.<|im_end|>",
        # LM Studio inline reasoning that mentions the prefix, then its separator
        'The prompt already has "Corrected:" so just give the sentence.'
        "__LM_STUDIO_INTERNAL_LSEP_SYNTHETIC_REASONING_END_f4e9a8d2c6b14d0c__"
        "He goes to the store every day.",
        "Draft. Corrected: He go to the store."
        "__LM_STUDIO_INTERNAL_LSEP_SYNTHETIC_REASONING_END_0a1b__"
        "Corrected: He goes to the store every day.",
    ],
)
def test_formatting_does_not_change_the_answer(output):
    assert is_accepted_any(ANSWER, extract_answer(output))


@pytest.mark.parametrize(
    "output",
    [
        "He go to the store every day.",
        "He goes to the store every day!",
        "He goes to the store everyday.",
        "",
        "Corrected:",
    ],
)
def test_real_differences_still_fail(output):
    assert not is_accepted_any(ANSWER, extract_answer(output))


@pytest.mark.parametrize(
    "contracted,expanded",
    [
        ("She doesn't like it.", "She does not like it."),
        ("They can't go.", "They cannot go."),
        ("They can not go.", "They cannot go."),
        ("We won't stay.", "We will not stay."),
        ("I'm sure they're here.", "I am sure they are here."),
        ("It's what's left.", "It is what is left."),
        ("We should've known you'll agree.", "We should have known you will agree."),
    ],
)
def test_contractions_match_expanded_forms(contracted, expanded):
    assert normalize_answer(contracted) == normalize_answer(expanded)


def test_possessive_its_is_not_a_contraction():
    answers = ["The dog chased its tail."]
    assert not is_accepted_any(answers, "The dog chased it's tail.")


def _dataset_items():
    return [json.loads(line) for line in DATASET_PATH.read_text().splitlines() if line]


def test_dataset_is_consistent():
    items = _dataset_items()
    assert len(items) == 100
    assert len({i["id"] for i in items}) == 100
    for item in items:
        answers = item["answers"]
        assert answers and len(set(answers)) == len(answers), item["id"]
        assert all(is_accepted_any(answers, a) for a in answers), item["id"]
        if item["question"] not in answers:
            # A sentence that needs fixing must not pass unchanged.
            assert not is_accepted_any(answers, item["question"]), item["id"]
    assert sum(i["question"] in i["answers"] for i in items) >= 6


def _run(evaluator, items, outputs, **kwargs):
    with (
        patch.object(grammar, "load_json_dataset_with_config", return_value=items),
        patch.object(grammar, "query_model", side_effect=outputs),
    ):
        return evaluator("model/a", "unused.jsonl", sleep=False, **kwargs)


@pytest.fixture
def save_details():
    """Turn on detail records the way ``--save-details`` does."""
    details_writer.set_save_details(True)


def test_accepts_any_listed_answer_and_writes_details(tmp_path, save_details):
    items = [
        {
            "id": "x1",
            "question": "The car needs washed.",
            "answers": ["The car needs to be washed.", "The car needs washing."],
        },
        {"id": "x2", "question": "He go.", "answers": ["He goes."]},
        {"id": "x3", "question": "", "answers": ["Skipped."]},
    ]
    outputs = [
        (
            "Corrected: **The car needs washing.**",
            {"stop_reason": "eos", "completion_tokens": 7},
        ),
        ("Corrected: He go.", {"stop_reason": "eosFound"}),
    ]
    result = _run(evaluate_grammar_dataset, items, outputs)
    assert (result["correct"], result["total"], result["skipped"]) == (1, 2, 1)
    assert result["dataset"] == "grammar"
    (path,) = (tmp_path / "details" / "grammar").glob("model_a-*.jsonl")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["id"] for r in records] == ["x1", "x2"]
    assert records[0]["extracted"] == "The car needs washing."
    assert records[0]["correct"] and not records[1]["correct"]
    assert records[0]["raw_output"] == "Corrected: **The car needs washing.**"
    assert records[0]["expected"] == items[0]["answers"]
    assert records[0]["completion_tokens"] == 7


def test_uses_minimal_edit_prompt():
    items = [{"question": "He go.", "answers": ["He goes."]}]
    with (
        patch.object(grammar, "load_json_dataset_with_config", return_value=items),
        patch.object(grammar, "query_model", return_value=("He goes.", {})) as query,
    ):
        evaluate_grammar_dataset("m", "unused.jsonl", sleep=False)
    prompt = query.call_args.args[0]
    assert "do not rephrase" in prompt
    assert "already correct, return it unchanged" in prompt
    assert "clarity" not in prompt
    assert prompt.endswith("Sentence: He go.\nCorrected:")


def test_truncated_and_failed_answers_are_reported(caplog):
    items = [{"question": f"Q{i}.", "answers": ["A."]} for i in range(3)]
    outputs = [
        ("", {"stop_reason": "maxPredictedTokensReached"}),
        ("", {"stop_reason": "length"}),
        ("", {"stop_reason": "error"}),
    ]
    with caplog.at_level(logging.WARNING):
        result = _run(evaluate_grammar_dataset, items, outputs)
    assert (result["correct"], result["total"]) == (0, 3)
    assert "2 answer(s) cut off at the token limit and 1 request error(s)" in (
        caplog.text
    )


def test_single_answer_field_is_accepted():
    """Simple custom datasets may give one "answer" string instead of a list."""
    items = [{"question": "He go.", "answer": "He goes."}]
    result = _run(evaluate_grammar_dataset, items, [("Corrected: **He goes.**", {})])
    assert (result["correct"], result["total"]) == (1, 1)


@pytest.mark.parametrize(
    "output,expected",
    [
        ("CORRECTED: Fixed sentence here.", "Fixed sentence here."),
        ("  This is the full response.  ", "This is the full response."),
        ("Corrected: Wrong. Actually, Corrected: Right answer.", "Right answer."),
        ("Let me think.\nCorrected: The final sentence.", "The final sentence."),
        ("   \n\t  ", ""),
    ],
)
def test_extract_answer_cases(output, expected):
    assert extract_answer(output) == expected


@given(st.text())
def test_extract_answer_never_crashes(text):
    assert isinstance(extract_answer(text), str)


def test_details_are_off_by_default(tmp_path):
    items = [{"question": "He go.", "answers": ["He goes."]}]
    result = _run(evaluate_grammar_dataset, items, [("He goes.", {})])
    assert result["correct"] == 1
    assert not (tmp_path / "details").exists()


def test_details_failure_does_not_stop_scoring(monkeypatch, tmp_path, save_details):
    blocker = tmp_path / "blocked"
    blocker.write_text("not a directory")
    monkeypatch.setattr(details_writer, "DEFAULT_DETAILS_DIR", blocker)
    items = [{"question": "He go.", "answers": ["He goes."]}]
    result = _run(evaluate_grammar_dataset, items, [("He goes.", {})])
    assert result["correct"] == 1
