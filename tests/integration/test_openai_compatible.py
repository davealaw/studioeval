"""Exercise real HTTP requests and accuracy reports without an inference server."""

import csv
import io
import json
import logging
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

from config.openai_config import load_openai_config
from core.compatible_evaluator import explicit_models, run_compatible_evaluation
from implementations.openai_compatible_client import (
    InferenceError,
    OpenAICompatibleClient,
)


@pytest.fixture
def server():
    calls = []
    responses = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, dict(self.headers), body))
            default = {
                "choices": [
                    {"message": {"content": "Answer: B"}, "finish_reason": "stop"}
                ]
            }
            configured = responses.get(body["model"], (200, default))
            status, payload = (
                configured.pop(0) if isinstance(configured, list) else configured
            )
            self.send_response(status)
            self.end_headers()
            self.wfile.write(
                payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            )

        def do_GET(self):
            calls.append((self.path, {}, {}))
            self.send_error(404)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}/prefix/v1", calls, responses
    httpd.shutdown()
    httpd.server_close()
    thread.join()


@pytest.fixture
def dataset_config(tmp_path):
    path = tmp_path / "questions.jsonl"
    items = [
        {
            "question": "What is 2+2?",
            "choices": {"A": "3", "B": "4", "C": "5", "D": "6"},
            "answer": "B",
        },
        {
            "question": "What is 1+1?",
            "choices": {"A": "2", "B": "3", "C": "4", "D": "5"},
            "answer": "A",
        },
    ]
    path.write_text("\n".join(json.dumps(item) for item in items))
    return [
        {
            "eval_type": "custom_mcq",
            "dataset_path": str(path),
            "dataset_name": "arithmetic",
            "sample_size": 2,
        }
    ]


@pytest.mark.parametrize("trailing_slash", ["", "/"])
@pytest.mark.parametrize("authenticated", [False, True])
def test_http_contract(server, monkeypatch, trailing_slash, authenticated):
    url, calls, responses = server
    monkeypatch.setenv("TEST_API_KEY", "secret-token")
    config = {
        "timeout": 3,
        "OPENAI_GENERATION_PARAMS": {"temperature": 0, "max_tokens": 50},
    }
    client = OpenAICompatibleClient(
        url + trailing_slash, config, "TEST_API_KEY" if authenticated else None
    )
    answer, stats = client.query_model("Question", "org/model", 4)
    assert answer == "Answer: B"
    assert stats["tokens_per_second"] is None
    assert stats["completion_tokens"] is None
    path, headers, body = calls[0]
    assert path == "/prefix/v1/chat/completions"
    assert headers.get("Authorization") == (
        "Bearer secret-token" if authenticated else None
    )
    assert body == {
        "model": "org/model",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Question"},
        ],
        "stream": False,
        "n": 1,
        "temperature": 0,
        "max_tokens": 50,
    }
    responses["usage"] = (
        200,
        {
            "choices": [{"message": {"content": " Answer: A "}}],
            "usage": {"completion_tokens": 2, "prompt_tokens": 10},
        },
    )
    assert client.query_model("Q", "usage")[1]["completion_tokens"] == 2
    client.load_model("unused")
    client.unload_model()
    for method in [
        client.list_models,
        client.list_models_with_arch,
        client.is_server_running,
    ]:
        with pytest.raises(NotImplementedError):
            method()
    assert len(calls) == 2


def test_default_generation_settings_are_sent(server):
    url, calls, _ = server
    client = OpenAICompatibleClient(url, load_openai_config())
    client.query_model("Question", "model")
    body = calls[0][2]
    assert body["temperature"] == 0.0
    assert body["top_p"] == 1.0
    assert body["max_tokens"] == 8192
    assert "max_completion_tokens" not in body
    assert "top_k" not in body
    assert "repetition_penalty" not in body


@pytest.mark.parametrize(
    "status,payload",
    [
        (401, {"error": "secret-token"}),
        (404, {}),
        (429, {}),
        (500, {}),
        (302, {}),
        (200, b"not json"),
        (200, {}),
        (200, {"choices": []}),
        (200, None),
        (200, {"choices": [{"message": {"content": " "}}]}),
        (200, {"choices": [{"message": {"content": None}}]}),
        (200, {"choices": [{"message": {"content": [{"text": "B"}]}}]}),
        (200, {"choices": [{"message": {}, "finish_reason": "length"}]}),
        (200, {"choices": [{"message": {"content": 42}, "finish_reason": "length"}]}),
        (
            200,
            {
                "choices": [
                    {"message": {"content": None}, "finish_reason": "tool_calls"}
                ]
            },
        ),
        (
            200,
            {
                "choices": [
                    {"message": {"content": None}, "finish_reason": "content_filter"}
                ]
            },
        ),
        (
            200,
            {
                "choices": [
                    {
                        "message": {"content": "", "tool_calls": [{"id": "call-1"}]},
                        "finish_reason": "length",
                    }
                ]
            },
        ),
        (
            200,
            {
                "choices": [
                    {
                        "message": {"content": "", "function_call": {"name": "test"}},
                        "finish_reason": "stop",
                    }
                ]
            },
        ),
    ],
)
def test_request_errors_are_not_answers(server, status, payload):
    url, calls, responses = server
    responses["broken"] = (status, payload)
    client = OpenAICompatibleClient(url, load_openai_config())
    with pytest.raises(InferenceError) as error:
        client.query_model("Question", "broken")
    assert "secret-token" not in str(error.value)
    assert len(calls) == 1  # No retries, redirects, or model-discovery probes.


@pytest.mark.parametrize("content", [None, "", " \n"])
@pytest.mark.parametrize("reason", ["length", "stop"])
def test_completed_empty_answer_counts_wrong_and_continues(
    server, dataset_config, tmp_path, content, reason
):
    url, calls, responses = server
    responses["limited"] = [
        (
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": content,
                            "reasoning_content": "Answer: B",
                        },
                        "finish_reason": reason,
                    }
                ]
            },
        ),
        (
            200,
            {
                "choices": [
                    {"message": {"content": "Answer: A"}, "finish_reason": "length"}
                ]
            },
        ),
        (
            200,
            {
                "choices": [
                    {"message": {"content": "Answer: B"}, "finish_reason": "stop"}
                ]
            },
        ),
        (
            200,
            {
                "choices": [
                    {"message": {"content": "Answer: A"}, "finish_reason": "stop"}
                ]
            },
        ),
    ]
    configs = [
        {**dataset_config[0], "sample_size": 0, "dataset_name": name}
        for name in ("arithmetic", "next_dataset")
    ]
    root = tmp_path / "results"
    assert run_compatible_evaluation(
        OpenAICompatibleClient(url, load_openai_config()),
        ["limited"],
        str(root),
        configs,
    )
    assert len(calls) == 4
    run = next(root.glob("*/run.json"))
    record = json.loads(run.read_text())
    assert record["status"] == record["models"][0]["status"] == "complete"
    assert record["models"][0]["completed_datasets"] == 2
    with (run.parent / "model-0.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [(r["correct"], r["total"], r["skipped"]) for r in rows] == [
        ("1", "2", "0"),
        ("2", "2", "0"),
    ]
    with (run.parent / "model_accuracy_summary.csv").open() as f:
        assert next(csv.DictReader(f))["overall"] == "75.0"


@pytest.mark.parametrize(
    "error,message",
    [
        (requests.ConnectTimeout, "connection timed out"),
        (requests.ReadTimeout, "request timed out"),
        (requests.Timeout, "request timed out"),
        (requests.ConnectionError, "connection failed or was interrupted"),
        (requests.RequestException, "HTTP request failed"),
    ],
)
def test_timeout_and_connection_errors(monkeypatch, error, message):
    post = Mock(side_effect=error("secret-token"))
    monkeypatch.setattr(requests, "post", post)
    config = {"timeout": 1.5, "OPENAI_GENERATION_PARAMS": {}}
    client = OpenAICompatibleClient("http://localhost:8000/v1", config)
    with pytest.raises(InferenceError, match=message) as caught:
        client.query_model("Q", "model")
    assert "secret-token" not in str(caught.value)
    if issubclass(error, requests.Timeout):
        assert "request timeout: 1.5s" in str(caught.value)
    if error in (requests.Timeout, requests.ReadTimeout):
        assert "--comm-config" in str(caught.value)
    assert post.call_args.kwargs["timeout"] == 1.5
    assert post.call_count == 1


@pytest.mark.parametrize(
    "url",
    [
        "file:///tmp/api",
        "http://",
        "http://u:secret@host/v1",
        "http://host/v1?key=secret",
        "http://host/#secret",
        "http://host:bad/v1",
        "http://host/a b",
    ],
)
def test_bad_urls_fail_locally(url):
    with pytest.raises(ValueError):
        OpenAICompatibleClient(url, load_openai_config())


@pytest.mark.parametrize("value", [None, "", " ", "bad\nkey"])
def test_missing_or_invalid_key(monkeypatch, value):
    monkeypatch.delenv("TEST_API_KEY", raising=False)
    if value is not None:
        monkeypatch.setenv("TEST_API_KEY", value)
    with pytest.raises(ValueError, match="environment variable"):
        OpenAICompatibleClient(
            "http://localhost/v1", load_openai_config(), "TEST_API_KEY"
        )


@pytest.mark.parametrize(
    "raw",
    [
        [],
        {"timeout": 0},
        {"timeout": True},
        {"timeout": "3"},
        {"timeout": float("inf")},
        {"OPENAI_GENERATION_PARAMS": []},
        {"OPENAI_GENERATION_PARAMS": {"model": "override"}},
        {"OPENAI_GENERATION_PARAMS": {"max_tokens": 10, "max_completion_tokens": 10}},
        {"OPENAI_GENERATION_PARAMS": {"temperature": float("nan")}},
    ],
)
def test_invalid_config(tmp_path, raw):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        load_openai_config(str(path))


def test_separate_config_and_explicit_models(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "GENERATION_PARAMS": {"topKSampling": 5},
                "OPENAI_GENERATION_PARAMS": {"max_completion_tokens": 50},
            }
        )
    )
    assert load_openai_config(str(path)) == {
        "timeout": 600,
        "OPENAI_GENERATION_PARAMS": {
            "temperature": 0.0,
            "top_p": 1.0,
            "max_completion_tokens": 50,
        },
    }
    path = tmp_path / "models.txt"
    path.write_text("org/a\norg/b\norg/a\n")
    assert explicit_models(None, str(path)) == ["org/a", "org/b"]
    assert explicit_models("org/a", None) == ["org/a"]
    for model, model_set in [
        (None, None),
        ("a", str(path)),
        (" ", None),
        (None, str(tmp_path / "missing")),
    ]:
        with pytest.raises(ValueError):
            explicit_models(model, model_set)


def test_real_dataset_batch_reporting(server, dataset_config, tmp_path, monkeypatch):
    url, calls, responses = server
    responses["bad"] = (500, {"error": "failure"})
    monkeypatch.chdir(tmp_path)
    client = OpenAICompatibleClient(url, load_openai_config())
    root = tmp_path / "results"
    assert not run_compatible_evaluation(
        client,
        ["good/../model", "bad", "good2"],
        str(root),
        dataset_config,
        raw_duration=True,
    )
    run = next(root.glob("*/run.json"))
    record = json.loads(run.read_text())
    assert record["status"] == "failed"
    assert [m["status"] for m in record["models"]] == ["complete", "failed", "complete"]
    assert record["models"][1]["partial"]
    assert not (tmp_path / "evaluation_summary.csv").exists()
    with (run.parent / "model_accuracy_summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["model"] for r in rows] == ["good/../model", "good2"]
    assert all(r["overall"] == "50.0" and r["tokens"] == "" for r in rows)
    assert all(r["time"].endswith("s") for r in rows)
    for index in [0, 2]:
        with (run.parent / f"model-{index}.csv").open() as f:
            assert next(iter(csv.DictReader(f)))["tok_per_sec"] == ""
    assert len(calls) == 5
    assert {path for path, _, _ in calls} == {"/prefix/v1/chat/completions"}
    assert run_compatible_evaluation(client, ["good2"], str(root), dataset_config)
    assert len(list(root.glob("*/run.json"))) == 2
    assert run.exists()  # A new run cannot overwrite the old evidence.
    other = OpenAICompatibleClient(url + "/other", load_openai_config())
    with pytest.raises(ValueError, match="different endpoint"):
        run_compatible_evaluation(other, ["good"], str(root), dataset_config)


def test_console_matches_native_presentation(
    server, dataset_config, tmp_path, monkeypatch
):
    output = io.StringIO()
    logger = logging.getLogger("core.compatible_evaluator")
    monkeypatch.setattr(logger, "handlers", [logging.StreamHandler(output)])
    monkeypatch.setattr(logger, "level", logging.INFO)
    monkeypatch.setattr(logger, "propagate", False)
    configs = [
        {**dataset_config[0], "dataset_name": "grammar"},
        {**dataset_config[0], "dataset_name": "creative_writing"},
    ]
    assert run_compatible_evaluation(
        OpenAICompatibleClient(server[0], load_openai_config()),
        ["test-model"],
        str(tmp_path / "output"),
        configs,
    )
    text = output.getvalue()
    assert text.startswith(
        "-----------------------------------------\n"
        "Starting evaluation...\n\n"
        "✅ Configuration validated successfully\n"
        "📊 Will evaluate 1 model(s) on 2 dataset(s)\n\n"
        "--- Evaluating test-model ---\n"
    )
    assert (
        "✅ grammar accuracy: 50.0% (1/2)\n"
        "📊 grammar average response tokens/sec: N/A\n\n"
        "✅ creative_writing accuracy: 50.0% (1/2)\n"
        "📊 creative_writing average response tokens/sec: N/A\n\n"
    ) in text
    assert "📄 Results saved to " in text
    assert "📊 Took " in text and " to evaluate test-model\n" in text
    assert (
        "📊 Overall accuracy: 50.0%\n"
        "📊 Overall average response tokens per second: N/A\n"
        "-----------------------------------------\n\n"
        "📄 Model accuracy summary updated in "
    ) in text
    assert "Loading model" not in text
    assert "test-model / grammar" not in text


def test_partial_dataset_failure(server, dataset_config, tmp_path):
    url, _, _ = server
    client = OpenAICompatibleClient(url, load_openai_config())
    configs = [
        *dataset_config,
        {
            **dataset_config[0],
            "dataset_name": "broken",
            "dataset_path": str(tmp_path / "missing.jsonl"),
        },
    ]
    root = tmp_path / "partial"
    assert not run_compatible_evaluation(client, ["model"], str(root), configs)
    run = next(root.glob("*/run.json"))
    record = json.loads(run.read_text())
    assert record["models"][0]["completed_datasets"] == 1
    assert (run.parent / "model-0.csv").exists()
    with (run.parent / "model_accuracy_summary.csv").open() as f:
        assert list(csv.DictReader(f)) == []


def test_existing_unrelated_output_is_preserved(server, dataset_config, tmp_path):
    root = tmp_path / "legacy"
    root.mkdir()
    old = root / "model_accuracy_summary.csv"
    old.write_text("existing results")
    with pytest.raises(ValueError, match="empty output directory"):
        run_compatible_evaluation(
            OpenAICompatibleClient(server[0], load_openai_config()),
            ["model"],
            str(root),
            dataset_config,
        )
    assert old.read_text() == "existing results"


def test_os_metadata_files_do_not_block_first_run(server, dataset_config, tmp_path):
    root = tmp_path / "fresh"
    root.mkdir()
    (root / ".DS_Store").write_bytes(b"\x00")
    (root / ".gitkeep").write_text("")
    assert run_compatible_evaluation(
        OpenAICompatibleClient(server[0], load_openai_config()),
        ["model"],
        str(root),
        dataset_config,
    )
    assert (root / "endpoint.json").exists()
    assert (root / ".DS_Store").read_bytes() == b"\x00"


def test_cli_without_lmstudio_imports(server, dataset_config, tmp_path):
    url, calls, _ = server
    config_path = tmp_path / "datasets.json"
    config_path.write_text(json.dumps(dataset_config))
    models_path = tmp_path / "models.txt"
    models_path.write_text("model-a\nmodel-b\n")
    script = Path(__file__).resolve().parents[2] / "studioeval.py"
    blocker = """
import importlib.abc, runpy, sys
class BlockNative(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == 'lmstudio' or fullname == 'models.model_handling':
            raise AssertionError('Native import in generic mode: ' + fullname)
sys.meta_path.insert(0, BlockNative())
script = sys.argv.pop(1)
sys.argv[0] = script
runpy.run_path(script, run_name='__main__')
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            blocker,
            str(script),
            "--backend",
            "openai-compatible",
            "--base-url",
            url,
            "--model-set",
            str(models_path),
            "--output-dir",
            str(tmp_path / "cli"),
            "--datasets-config",
            str(config_path),
            "--sample-size",
            "1",
        ],
        cwd=script.parent,
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ, "HF_HUB_OFFLINE": "1"},
    )
    assert result.returncode == 0, result.stderr
    assert len(calls) == 2
    record = json.loads(next((tmp_path / "cli").glob("*/run.json")).read_text())
    assert record["status"] == "complete"


@pytest.mark.parametrize("name", ["model", "overall", "time", "tokens", "arithmetic"])
def test_ambiguous_dataset_names_rejected(server, dataset_config, tmp_path, name):
    configs = [*dataset_config, {**dataset_config[0], "dataset_name": name}]
    with pytest.raises(ValueError, match="Dataset names"):
        run_compatible_evaluation(
            OpenAICompatibleClient(server[0], load_openai_config()),
            ["model"],
            str(tmp_path / "output"),
            configs,
        )
    assert not server[1]
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("outcome", [None, {"total": 0}, KeyboardInterrupt()])
def test_empty_or_interrupted_run_is_never_complete(
    server, dataset_config, tmp_path, monkeypatch, outcome
):
    evaluate = (
        Mock(side_effect=outcome)
        if isinstance(outcome, BaseException)
        else Mock(return_value=outcome)
    )
    monkeypatch.setattr(
        "core.evaluator.EvaluationOrchestrator._evaluate_single_dataset", evaluate
    )
    root = tmp_path / "output"
    client = OpenAICompatibleClient(server[0], load_openai_config())
    if isinstance(outcome, KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            run_compatible_evaluation(client, ["model"], str(root), dataset_config)
        expected = "interrupted"
    else:
        assert not run_compatible_evaluation(
            client, ["model"], str(root), dataset_config
        )
        expected = "failed"
    record = json.loads(next(root.glob("*/run.json")).read_text())
    assert record["status"] == expected
    assert record["models"][0]["status"] == expected
    assert record["models"][0]["partial"]


@pytest.mark.parametrize(
    "field,value", [("eval_type", []), ("dataset_name", []), ("dataset_name", "")]
)
def test_invalid_dataset_field_types_fail_before_requests(
    server, dataset_config, tmp_path, field, value
):
    configs = [{**dataset_config[0], field: value}]
    with pytest.raises(ValueError):
        run_compatible_evaluation(
            OpenAICompatibleClient(server[0], load_openai_config()),
            ["model"],
            str(tmp_path / "invalid"),
            configs,
        )
    assert not server[1]
