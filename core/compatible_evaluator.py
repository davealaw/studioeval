"""Accuracy runs and isolated reports for externally managed HTTP models."""

import csv
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit
from uuid import uuid4

from core.evaluator import EvaluationOrchestrator
from core.model_manager import ModelManager
from implementations.openai_compatible_client import OpenAICompatibleClient
from models.model_loading import load_model_set_file
from utils.timing_utils import format_duration

logger = logging.getLogger(__name__)

DEFAULT_RESULTS_ROOT = Path("results") / "openai-compatible"

# OS and placeholder files that do not make a directory "used" for a first run.
IGNORED_METADATA_FILES = {".DS_Store", "Thumbs.db", "desktop.ini", ".gitkeep"}


def default_output_dir(base_url: str) -> Path:
    """Derive a per-endpoint results directory, e.g. results/openai-compatible/
    localhost-11434-v1, so different servers never share reports by default."""
    url = urlsplit(base_url)
    port = url.port or (443 if url.scheme == "https" else 80)
    parts = [(url.hostname or "").replace(":", "_"), str(port)]
    parts += [p for p in url.path.split("/") if p not in ("", ".", "..")]
    name = "-".join(re.sub(r"[^A-Za-z0-9._]+", "_", p) for p in parts)
    return DEFAULT_RESULTS_ROOT / name


def explicit_models(model: Optional[str], model_set: Optional[str]) -> list[str]:
    if bool(model) == bool(model_set):
        raise ValueError("Specify exactly one of --model or --model-set")
    models = [model] if model else load_model_set_file(model_set or "")
    if not models or any(not isinstance(m, str) or not m.strip() for m in models):
        raise ValueError("Model selection must contain nonempty model IDs")
    return list(dict.fromkeys(models))


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_compatible_evaluation(
    client: OpenAICompatibleClient,
    models: list[str],
    output_dir: str,
    datasets_config=None,
    sample_size: int = 0,
    seed: int = 42,
    cli_explicit_args: Optional[set[str]] = None,
    raw_duration: bool = False,
) -> bool:
    logger.info("-" * 41)
    logger.info("Starting evaluation...\n")
    orchestrator = EvaluationOrchestrator(ModelManager(client))
    try:
        datasets = orchestrator._load_datasets_config(datasets_config)
    except (KeyError, TypeError) as e:
        raise ValueError("Invalid dataset configuration") from e
    if not datasets:
        raise ValueError("At least one dataset is required")
    names = [d["dataset_name"] for d in datasets]
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("Dataset names must be nonempty strings")
    if len(set(names)) != len(names) or {"model", "overall", "time", "tokens"} & set(
        names
    ):
        raise ValueError(
            "Dataset names must be unique and not reserved summary columns"
        )
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    identity = root / "endpoint.json"
    if identity.exists():
        if json.loads(identity.read_text()) != {"base_url": client.base_url}:
            raise ValueError("Output directory belongs to a different endpoint")
    else:
        if any(p.name not in IGNORED_METADATA_FILES for p in root.iterdir()):
            raise ValueError(
                "Use an empty output directory for the first compatible run"
            )
        with identity.open("x") as f:
            json.dump({"base_url": client.base_url}, f)

    run_id = uuid4().hex
    run_dir = root / run_id
    run_dir.mkdir()
    record: dict[str, Any] = {
        "run_id": run_id,
        "backend": "openai-compatible",
        "base_url": client.base_url,
        "model_ids": models,
        "communication_config": client.config,
        "datasets_config": datasets,
        "sample_size": sample_size,
        "seed": seed,
        "cli_explicit_args": sorted(cli_explicit_args or []),
        "status": "running",
        "models": [],
    }
    record_path = run_dir / "run.json"

    def save_record():
        temporary = run_dir / "run.json.tmp"
        temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        temporary.replace(record_path)

    save_record()
    logger.info("✅ Configuration validated successfully")
    logger.info(
        "📊 Will evaluate %s model(s) on %s dataset(s)\n", len(models), len(datasets)
    )
    summary = []
    success = True
    fields = ["dataset", "correct", "total", "skipped", "accuracy", "tok_per_sec"]
    for index, model_id in enumerate(models):
        logger.info("--- Evaluating %s ---", model_id)
        started = time.monotonic()
        results: list[dict[str, Any]] = []
        model_record: dict[str, Any] = {
            "model": model_id,
            "status": "running",
            "results_file": f"model-{index}.csv",
        }
        record["models"].append(model_record)
        save_record()
        try:
            for dataset in datasets:
                model_record["current_dataset"] = dataset["dataset_name"]
                save_record()
                result = orchestrator._evaluate_single_dataset(
                    model_id,
                    dataset,
                    sample_size,
                    seed,
                    cli_explicit_args,
                    strict=True,
                )
                if not result or result["total"] == 0:
                    raise ValueError("Dataset produced no scored answers")
                results.append(result)
                _write_csv(run_dir / model_record["results_file"], results, fields)
                logger.info(
                    "✅ %s accuracy: %s%% (%s/%s)",
                    result["dataset"],
                    result["accuracy"],
                    result["correct"],
                    result["total"],
                )
                logger.info(
                    "📊 %s average response tokens/sec: N/A\n", result["dataset"]
                )
            model_record["status"] = "complete"
        except (RuntimeError, ValueError, OSError, KeyError, TypeError) as e:
            success = False
            model_record.update(status="failed", error=str(e), partial=True)
            logger.error(
                "%s / %s failed: %s", model_id, model_record.get("current_dataset"), e
            )
        except KeyboardInterrupt:
            model_record.update(status="interrupted", partial=True)
            record["status"] = "interrupted"
            save_record()
            raise
        elapsed = time.monotonic() - started
        model_record["elapsed_seconds"] = elapsed
        model_record["completed_datasets"] = len(results)
        if model_record["status"] == "complete":
            total = sum(r["total"] for r in results)
            summary.append(
                {
                    "model": model_id,
                    "overall": round(
                        sum(r["correct"] for r in results) / total * 100,
                        2,
                    ),
                    "time": f"{elapsed:.2f}s"
                    if raw_duration
                    else format_duration(elapsed),
                    "tokens": None,
                    **{r["dataset"]: r["accuracy"] for r in results},
                }
            )
            logger.info(
                "📄 Results saved to %s", run_dir / model_record["results_file"]
            )
            logger.info("📊 Took %s to evaluate %s", summary[-1]["time"], model_id)
            logger.info("📊 Overall accuracy: %s%%", summary[-1]["overall"])
            logger.info("📊 Overall average response tokens per second: N/A")
        save_record()
        logger.info("-" * 41 + "\n")

    # Each run owns its summary; failed models cannot inherit an older success row.
    dataset_names = sorted({r["dataset_name"] for r in datasets})
    _write_csv(
        run_dir / "model_accuracy_summary.csv",
        summary,
        ["model", *dataset_names, "overall", "time", "tokens"],
    )
    record["status"] = "complete" if success else "failed"
    record["summary_file"] = "model_accuracy_summary.csv"
    save_record()
    logger.info(
        "📄 Model accuracy summary updated in %s",
        run_dir / "model_accuracy_summary.csv",
    )
    return success
