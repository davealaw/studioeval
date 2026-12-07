"""Inference-only client for servers exposing text Chat Completions."""

import os
from typing import Any, Optional
from urllib.parse import urlsplit

import requests

from interfaces.model_client import ModelClient


class InferenceError(RuntimeError):
    """A transport/protocol failure, distinct from a completed unanswered question."""


class OpenAICompatibleClient(ModelClient):
    def __init__(
        self,
        base_url: str,
        config: dict[str, Any],
        api_key_env: Optional[str] = None,
    ):
        url = urlsplit(base_url)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
            or any(c.isspace() for c in base_url)
        ):
            raise ValueError(
                "base-url must be an HTTP(S) API root "
                "without credentials, query, or fragment"
            )
        # Validate the port locally, before creating output files or making requests.
        _ = url.port
        self.base_url = base_url.rstrip("/")
        self.config = config
        self.headers = {"Content-Type": "application/json"}
        if api_key_env:
            key = os.environ.get(api_key_env)
            if not key or not key.strip() or "\r" in key or "\n" in key:
                raise ValueError(
                    "The requested API key environment variable is missing or invalid"
                )
            self.headers["Authorization"] = f"Bearer {key}"

    def query_model(
        self,
        prompt: str,
        model_id: str,
        current: int = 0,
    ) -> tuple[str, dict[str, Any]]:
        body = {
            **self.config["OPENAI_GENERATION_PARAMS"],
            "model": model_id,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "n": 1,
        }
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                json=body,
                headers=self.headers,
                timeout=self.config["timeout"],
                allow_redirects=False,
            )
        # Exceptions and server bodies may echo credentials; never log them.
        except requests.ConnectTimeout:
            raise InferenceError(
                "Inference connection timed out "
                f"(request timeout: {self.config['timeout']}s); "
                "check the server address and availability"
            ) from None
        except requests.Timeout:
            raise InferenceError(
                "Inference request timed out "
                f"(request timeout: {self.config['timeout']}s); "
                "for slow responses, increase timeout in --comm-config"
            ) from None
        except requests.ConnectionError:
            raise InferenceError(
                "Inference connection failed or was interrupted; "
                "check the server logs and availability"
            ) from None
        except requests.RequestException:
            raise InferenceError("Inference HTTP request failed") from None
        with response:
            if response.status_code != 200:
                raise InferenceError(
                    f"Inference request failed (HTTP {response.status_code})"
                )
            try:
                data = response.json()
                choice = data["choices"][0]
                message = choice["message"]
                content = message["content"]
            except (ValueError, KeyError, IndexError, TypeError):
                raise InferenceError(
                    "Invalid response: expected assistant message content"
                ) from None
            reason = choice.get("finish_reason")
            if message.get("tool_calls") or message.get("function_call"):
                raise InferenceError("Unsupported response: tool/function calls")
            # A completed empty answer must reach the same scorers as native output.
            if reason in ("stop", "length") and content is None:
                content = ""
            if not isinstance(content, str) or (
                not content.strip() and reason not in ("stop", "length")
            ):
                # Only report known reason strings, never arbitrary server text.
                detail = (
                    f" (finish_reason={reason})"
                    if reason in ("length", "stop", "content_filter", "tool_calls")
                    else ""
                )
                raise InferenceError("No textual assistant answer" + detail)
            usage = data.get("usage")
            if not isinstance(usage, dict):
                usage = {}
            stats = {
                name: usage.get(name)
                for name in (
                    "prompt_tokens",
                    "completion_tokens",
                    "total_tokens",
                )
            }
            stats.update(
                tokens_per_second=None,
                stop_reason=choice.get("finish_reason"),
                structured=False,
            )
            return content.strip(), stats

    def is_server_running(self) -> bool:
        raise NotImplementedError(
            "Connectivity is checked by the first inference request"
        )

    def list_models(self) -> list[str]:
        raise NotImplementedError(
            "Specify model IDs explicitly; discovery is not supported"
        )

    def list_models_with_arch(self) -> dict[str, str]:
        raise NotImplementedError("Architecture discovery is not supported")

    def load_model(self, model_id: str) -> None:
        """The serving application manages model loading."""

    def unload_model(self, model_id: Optional[str] = None) -> None:
        """The serving application manages model unloading."""
