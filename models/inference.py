"""Route evaluator requests without importing the native SDK for HTTP runs."""

from typing import Any, Optional

from interfaces.model_client import ModelClient


def query_model(
    prompt: str,
    model_key: str = "local-model",
    current: int = 0,
    *,
    client: Optional[ModelClient] = None,
) -> tuple[str, dict[str, Any]]:
    if client is not None:
        return client.query_model(prompt, model_key, current)
    from models.model_handling import query_model as native_query

    return native_query(prompt, model_key=model_key, current=current)


def add_token_speed(total: Optional[float], stats: dict[str, Any]) -> Optional[float]:
    """A missing measurement makes the average unavailable, not zero."""
    speed = stats.get("tokens_per_second", 0.0)
    return None if total is None or speed is None else total + speed
