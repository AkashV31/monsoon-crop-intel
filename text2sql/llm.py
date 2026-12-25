"""LLM provider layer. The provider is chosen by the LLM_PROVIDER env var (see .env.example).

Only two operations are needed, so any provider fits behind this small interface:
  * ``generate_json(system, user, schema)`` -> dict matching a JSON schema
  * ``generate_text(system, user)``         -> str
Implemented: ``anthropic`` (Claude) and ``google`` (Gemini).
To add a provider, implement :class:`LLMClient` and register it in ``PROVIDERS``.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import re
import time
from typing import Any, Protocol

from common.config import get_settings

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """The model could not produce an answer (refusal, truncation, API/auth failure)."""


def _network_errors() -> tuple[type[Exception], ...]:
    """Connection-failure classes of every HTTP library the Google SDK may use.

    Newer SDK versions use ``httpx2``, a fork of ``httpx`` with its own classes: catching only one lets the other
    through as an unhandled error."""
    found = []
    for name in ("httpx", "httpx2"):
        try:
            found.append(importlib.import_module(name).TransportError)
        except ImportError:
            continue
    return tuple(found)


class LLMClient(Protocol):
    """Minimal interface the text-to-SQL service needs from any LLM provider."""

    model: str

    def generate_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Return the model's answer parsed as JSON matching `schema`; raise LLMError on any failure."""

    def generate_text(self, system: str, user: str) -> str:
        """Return the model's plain-text answer; raise LLMError on any failure."""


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
        """Return the model's answer parsed as JSON matching `schema`; raise LLMError on any failure."""
        text = self._call(system, user, {"type": "json_schema", "schema": schema})
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise LLMError("The model returned invalid JSON.") from e

    def generate_text(self, system: str, user: str) -> str:
        """Return the model's plain-text answer; raise LLMError on any failure."""
        return self._call(system, user, None).strip()


class GoogleLLM:
    """Gemini via Google's official ``google-genai`` SDK (Gemini Developer API).

    Credentials: ``LLM_API_KEY`` if set, otherwise the SDK's normal resolution
    (GEMINI_API_KEY / GOOGLE_API_KEY). Get a key at https://aistudio.google.com/apikey.
    ``effort`` maps to Gemini's ``thinking_level`` (low / medium / high).
    """

    def __init__(self, model: str, api_key: str | None, effort: str, max_tokens: int) -> None:
        from google import genai  # lazy import, like the Anthropic client
        from google.genai import errors, types

        self._errors, self._types, self._network = errors, types, _network_errors()
        try:
            self.client = genai.Client(api_key=api_key) if api_key else genai.Client()
        except ValueError as e:   # raised by the SDK when no API key can be found
            raise LLMError("No LLM credentials found. Set LLM_API_KEY in .env (or GEMINI_API_KEY).") from e
        self.model, self.max_tokens = model, max_tokens
        level = effort.strip().upper()
        self.thinking_level = level if level in types.ThinkingLevel.__members__ else None
        self.model_version: str | None = None   # exact model that answered (aliases like *-latest resolve here)
        self.sleep = time.sleep                  # replaced in tests

    RETRY_CODES = (429, 500, 503)          # per-minute quota / temporary overload: worth waiting for
    RETRY_DELAYS = (10, 30, 60, 60)        # seconds; a server-suggested retryDelay takes precedence
    MAX_WAIT = 120                         # a longer suggested wait means a daily quota: give up instead

    @staticmethod
    def _suggested_delay(err: Exception) -> float | None:
        """The RetryInfo delay Google attaches to 429s (e.g. "retryDelay": "17s"), if any."""
        m = re.search(r"retryDelay['\"]?\s*:\s*['\"](\d+(?:\.\d+)?)s", str(getattr(err, "details", "")) + str(err))
        return float(m.group(1)) if m else None

    def _generate(self, config: dict[str, Any], user: str):
        """generate_content with waits and retries on 429/500/503 and one retry of a dropped connection."""
        errors, types = self._errors, self._types
        dropped = False
        for attempt in range(len(self.RETRY_DELAYS) + 1):
            try:
                return self.client.models.generate_content(
                    model=self.model, contents=user, config=types.GenerateContentConfig(**config),
                )
            except errors.APIError as e:
                if getattr(e, "code", None) not in self.RETRY_CODES or attempt == len(self.RETRY_DELAYS):
                    raise
                delay = self._suggested_delay(e) or self.RETRY_DELAYS[attempt]
                if delay > self.MAX_WAIT:
                    raise LLMError(f"Gemini quota exhausted (server asks to wait {delay / 3600:.1f} h); "
                                   "likely the free tier's daily limit - try again after it resets.") from e
                log.warning("Gemini %s (%s); retry %d in %.0fs", e.code, getattr(e, "status", ""), attempt + 1, delay)
                self.sleep(delay)
            except self._network as e:
                if dropped:
                    raise
                dropped = True
                log.warning("Connection to Gemini failed (%s); retrying once", type(e).__name__)
                self.sleep(1)
        raise AssertionError("unreachable")

    def _call(self, system: str, user: str, schema: dict | None) -> str:
        errors, types = self._errors, self._types
        config: dict[str, Any] = {"system_instruction": system, "max_output_tokens": self.max_tokens}
        if self.thinking_level:
            config["thinking_config"] = types.ThinkingConfig(thinking_level=self.thinking_level)
        if schema is not None:
            config["response_mime_type"] = "application/json"
            config["response_json_schema"] = schema
        try:
            response = self._generate(config, user)
        except errors.APIError as e:
            code = getattr(e, "code", None)
            if code == 400 and self.thinking_level and "thinking" in str(e).lower():
                log.warning("Model %s rejected thinking_level=%s; using its default.", self.model, self.thinking_level)
                self.thinking_level = None   # not every Gemini model accepts every level
                return self._call(system, user, schema)
            if code in (401, 403) or (code == 400 and "API key" in str(e)):
                raise LLMError("LLM authentication failed - check LLM_API_KEY in .env.") from e
            if code == 429:
                raise LLMError("LLM rate limit or free-tier quota still exceeded after retries.") from e
            if code == 404:
                raise LLMError(f"Gemini model '{self.model}' not found - check LLM_MODEL in .env.") from e
            raise LLMError(f"LLM API error {code}: {getattr(e, 'message', e)}") from e
        except self._network as e:
            raise LLMError("Could not reach the LLM API (network error).") from e
        self.model_version = response.model_version or self.model_version
        feedback = response.prompt_feedback
        if feedback is not None and feedback.block_reason:
            raise LLMError("The model declined this request.")
        candidate = response.candidates[0] if response.candidates else None
        reason = candidate.finish_reason if candidate else None
        if reason == types.FinishReason.MAX_TOKENS:
            raise LLMError("The model's answer was cut off (max_tokens).")
        if reason is not None and reason not in (types.FinishReason.STOP, types.FinishReason.FINISH_REASON_UNSPECIFIED):
            raise LLMError("The model declined this request.")
        text = response.text
        if not text:
            raise LLMError("The model returned no text.")
        return text

    def generate_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Return the model's answer parsed as JSON matching `schema`; raise LLMError on any failure."""
        text = self._call(system, user, schema)
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise LLMError("The model returned invalid JSON.") from e

    def generate_text(self, system: str, user: str) -> str:
        """Return the model's plain-text answer; raise LLMError on any failure."""
        return self._call(system, user, None).strip()


PROVIDERS = {"anthropic": AnthropicLLM, "google": GoogleLLM}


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
