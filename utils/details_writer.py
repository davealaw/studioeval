"""Optional per-question records for diagnosing a benchmark.

Records are written only when saving is turned on (``--save-details``), one
JSON line per question, to
``results/details/<dataset>/<model>-<timestamp>-<id>.jsonl``. They are meant
for checking why a benchmark scored the way it did, or for rescoring saved
outputs later; normal runs write nothing.
"""

import json
import logging
import re
import time
from pathlib import Path
from types import TracebackType
from typing import IO, Any, Optional
from uuid import uuid4

logger = logging.getLogger(__name__)

DEFAULT_DETAILS_DIR = Path("results") / "details"

_save_details = False


def set_save_details(enabled: bool) -> None:
    """Turn detail records on or off for this process (``--save-details``)."""
    global _save_details
    _save_details = enabled


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._") or "unnamed"


class DetailsWriter:
    """Write one JSON line per question; failures never affect scoring.

    Args:
        dataset_name: Dataset name, used as the subdirectory.
        model_id: Model identifier, used in the file name.
        enabled: Force writing on or off. By default it follows
            ``set_save_details`` (the ``--save-details`` option).
    """

    def __init__(
        self, dataset_name: str, model_id: str, enabled: Optional[bool] = None
    ):
        self.dataset_name = dataset_name
        self.path: Optional[Path] = None
        self._file: Optional[IO[str]] = None
        if enabled is None:
            enabled = _save_details
        if not enabled:
            return

        stamp = time.strftime("%Y%m%d-%H%M%S")
        directory = DEFAULT_DETAILS_DIR / _safe_name(dataset_name)
        try:
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"{_safe_name(model_id)}-{stamp}-{uuid4().hex[:6]}.jsonl"
            self._file = path.open("x", encoding="utf-8")
            self.path = path
        except OSError as e:
            logger.warning("Could not write %s details: %s", dataset_name, e)

    def write(self, record: dict[str, Any]) -> None:
        if self._file is not None:
            self._file.write(json.dumps(record, ensure_ascii=False) + "\n")

    def add(
        self,
        *,
        index: int,
        question: Any,
        prompt: str,
        expected: Any,
        raw_output: str,
        extracted: Any,
        correct: bool,
        stats: dict[str, Any],
        item_id: Any = None,
    ) -> None:
        """Write one question's record in the shared format."""
        if self._file is None:
            return
        self.write(
            {
                "index": index,
                "id": item_id,
                "question": question,
                "prompt": prompt,
                "expected": expected,
                "raw_output": raw_output,
                "extracted": extracted,
                "correct": correct,
                "stop_reason": stats.get("stop_reason"),
                "completion_tokens": stats.get("completion_tokens"),
            }
        )

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
            logger.info("📝 %s per-question details: %s", self.dataset_name, self.path)

    def __enter__(self) -> "DetailsWriter":
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[TracebackType],
    ) -> None:
        self.close()
