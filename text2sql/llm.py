"""LLM provider layer. The provider is chosen by the LLM_PROVIDER env var (see .env.example).

Only two operations are needed, so any provider fits behind this small interface:
  * ``generate_json(system, user, schema)`` -> dict matching a JSON schema
  * ``generate_text(system, user)``         -> str
To add a provider, implement :class:`LLMClient` and register it in ``PROVIDERS``.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Protocol

from common.config import get_settings

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """The model could not produce an answer (refusal, truncation, API/auth failure)."""


class LLMClient(Protocol):
    """Minimal interface the text-to-SQL service needs from any LLM provider."""

    model: str

    def generate_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]: ...

    def generate_text(self, system: str, user: str) -> str: ...


class AnthropicLLM:
    """Claude via the official ``anthropic`` SDK.

    Credentials: ``LLM_API_KEY`` if set, otherwise the SDK's normal resolution
    (ANTHROPIC_API_KEY or an ``ant auth login`` profile). Server-side refusal fallbacks
    are enabled (``fallbacks="default"``) so a safety decline is retried on a fallback model.
    """

    FALLBACK_BETA = "server-side-fallback-2026-07-01"

    def __init__(self, model: str, api_key: str | None, effort: str, max_tokens: int) -> None:
        import anthropic  # imported lazily so tests and offline use do not need the SDK configured

        self._anthropic = anthropic
        self.client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        self.model, self.effort, self.max_tokens = model, effort, max_tokens

    def _call(self, system: str, user: str, fmt: dict | None) -> str:
        a = self._anthropic
        output_config: dict[str, Any] = {"effort": self.effort}
        if fmt is not None:
            output_config["format"] = fmt
        try:
            response = self.client.beta.messages.create(
                model=self.model, max_tokens=self.max_tokens, system=system,
                messages=[{"role": "user", "content": user}], output_config=output_config,
                betas=[self.FALLBACK_BETA], fallbacks="default",
            )
        except TypeError as e:   # raised by the SDK when no credential could be resolved at all
            if "authentication" not in str(e).lower():
                raise
            raise LLMError("No LLM credentials found. Set LLM_API_KEY in .env, or run `ant auth login`.") from e
        except a.AuthenticationError as e:
            raise LLMError("LLM authentication failed - check LLM_API_KEY in .env (or run `ant auth login`).") from e
        except a.RateLimitError as e:
            raise LLMError("LLM rate limit reached; try again shortly.") from e
        except a.APIStatusError as e:
            raise LLMError(f"LLM API error {e.status_code}: {e.message}") from e
        except a.APIConnectionError as e:
            raise LLMError("Could not reach the LLM API (network error).") from e
        if response.stop_reason == "refusal":
            raise LLMError("The model declined this request.")
        if response.stop_reason == "max_tokens":
            raise LLMError("The model's answer was cut off (max_tokens).")
        text = next((b.text for b in response.content if b.type == "text"), None)
        if text is None:
            raise LLMError("The model returned no text.")
        return text

    def generate_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        text = self._call(system, user, {"type": "json_schema", "schema": schema})
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise LLMError("The model returned invalid JSON.") from e

    def generate_text(self, system: str, user: str) -> str:
        return self._call(system, user, None).strip()


PROVIDERS = {"anthropic": AnthropicLLM}


def get_llm() -> LLMClient:
    """Build the configured LLM client from .env (LLM_PROVIDER, LLM_MODEL, LLM_API_KEY) and settings."""
    cfg = get_settings()["text_to_sql"]   # also loads .env
    provider = (os.getenv("LLM_PROVIDER") or cfg["default_provider"]).strip().lower()
    if provider not in PROVIDERS:
        raise LLMError(f"Unknown LLM_PROVIDER '{provider}'. Implemented: {', '.join(PROVIDERS)}.")
    model = (os.getenv("LLM_MODEL") or "").strip() or cfg["default_models"][provider]
    api_key = (os.getenv("LLM_API_KEY") or "").strip() or None
    log.info("LLM provider=%s model=%s (key from %s)", provider, model, "LLM_API_KEY" if api_key else "SDK default")
    return PROVIDERS[provider](model=model, api_key=api_key, effort=cfg["effort"], max_tokens=cfg["max_tokens"])
