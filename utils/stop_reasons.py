"""Count answers that did not finish normally, so a score can be read in
context: a truncated answer is scored as wrong without being a wrong answer."""

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Stop reasons meaning the answer was cut off at the token limit
# (LM Studio SDK and OpenAI-compatible spellings).
TRUNCATED_STOP_REASONS = {"maxPredictedTokensReached", "length"}


class StopReasonTally:
    """Track truncated answers and request errors for one dataset run."""

    def __init__(self) -> None:
        self.truncated = 0
        self.errors = 0

    def add(self, stats: dict[str, Any]) -> Optional[str]:
        """Record one answer's stop reason and return it."""
        stop_reason = stats.get("stop_reason")
        if stop_reason in TRUNCATED_STOP_REASONS:
            self.truncated += 1
        elif stop_reason == "error":
            self.errors += 1
        return stop_reason

    def warn(self, dataset_name: str) -> None:
        """Log a warning if any answer was cut off or lost to an error."""
        if self.truncated or self.errors:
            logger.warning(
                "⚠️ %s: %s answer(s) cut off at the token limit and %s request "
                "error(s) were scored as incorrect",
                dataset_name,
                self.truncated,
                self.errors,
            )
