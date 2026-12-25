"""GoogleLLM (Gemini) adapter tests. No network: the SDK client is replaced by a stub that
returns real ``google.genai.types`` response objects built from hand-written (SYNTHETIC) payloads."""

from __future__ import annotations

import pytest

pytest.importorskip("google.genai")
from google.genai import errors, types  # noqa: E402

from text2sql import llm as llm_mod  # noqa: E402
from text2sql.llm import GoogleLLM, LLMError  # noqa: E402


def _response(text: str = "", finish: str = "STOP", block: str | None = None) -> types.GenerateContentResponse:
    payload: dict = {"model_version": "gemini-test-001"}
    if block:
        payload["prompt_feedback"] = {"block_reason": block}
    else:
        payload["candidates"] = [{"content": {"role": "model", "parts": [{"text": text}]}, "finish_reason": finish}]
    return types.GenerateContentResponse.model_validate(payload)


class _Models:
    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), []

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def _client(outcomes, effort: str = "medium") -> tuple[GoogleLLM, _Models]:
    c = GoogleLLM(model="gemini-test", api_key="test-key-not-real", effort=effort, max_tokens=1000)
    models = _Models(outcomes)
    c.client = type("Stub", (), {"models": models})()
    c.sleeps = []
    c.sleep = c.sleeps.append   # record waits instead of sleeping
    return c, models


def test_json_call_sends_schema_system_and_thinking_level():
    c, models = _client([_response('{"sql": "SELECT 1", "explanation": "x", "cannot_answer": false}')])
    schema = {"type": "object", "properties": {"sql": {"type": "string"}}}
    out = c.generate_json("SYSTEM RULES", "the question", schema)
    assert out["sql"] == "SELECT 1"
    cfg = models.calls[0]["config"]
    assert cfg.system_instruction == "SYSTEM RULES" and models.calls[0]["contents"] == "the question"
    assert cfg.response_mime_type == "application/json" and cfg.response_json_schema == schema
    assert cfg.thinking_config.thinking_level == types.ThinkingLevel.MEDIUM
    assert c.model_version == "gemini-test-001"


def test_text_call_has_no_schema():
    c, models = _client([_response("  Punjab had the highest yield.  ")])
    assert c.generate_text("s", "u") == "Punjab had the highest yield."
    assert models.calls[0]["config"].response_json_schema is None


@pytest.mark.parametrize("resp, msg", [
    (_response(block="SAFETY"), "declined"),
    (_response("partial", finish="SAFETY"), "declined"),
    (_response('{"sql": "SEL', finish="MAX_TOKENS"), "cut off"),
    (_response(""), "no text"),
])
def test_bad_responses_become_llm_errors(resp, msg):
    c, _ = _client([resp])
    with pytest.raises(LLMError, match=msg):
        c.generate_text("s", "u")


def test_invalid_json_is_an_llm_error():
    c, _ = _client([_response("not json")])
    with pytest.raises(LLMError, match="invalid JSON"):
        c.generate_json("s", "u", {"type": "object"})


def _api_error(code: int, message: str = "boom") -> errors.APIError:
    return errors.APIError(code, {"error": {"message": message, "status": "X"}})


@pytest.mark.parametrize("code, msg", [(401, "authentication"), (403, "authentication"), (404, "not found")])
def test_api_errors_are_mapped_without_retry(code, msg):
    c, models = _client([_api_error(code)])
    with pytest.raises(LLMError, match=msg):
        c.generate_text("s", "u")
    assert len(models.calls) == 1 and c.sleeps == []


@pytest.mark.parametrize("code, msg", [(429, "rate limit"), (503, "API error 503"), (500, "API error 500")])
def test_transient_errors_retry_then_give_up(code, msg):
    c, models = _client([_api_error(code)] * 5)
    with pytest.raises(LLMError, match=msg):
        c.generate_text("s", "u")
    assert len(models.calls) == 5 and c.sleeps == list(GoogleLLM.RETRY_DELAYS)


def test_transient_error_then_success_and_server_delay_is_used():
    quota = errors.APIError(429, {"error": {"message": "quota", "status": "RESOURCE_EXHAUSTED", "details": [
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "17s"}]}})
    c, models = _client([_api_error(503), quota, _response("ok")])
    assert c.generate_text("s", "u") == "ok"
    assert c.sleeps == [10, 17.0] and len(models.calls) == 3


def test_unsupported_thinking_level_is_dropped_and_retried():
    err = errors.APIError(400, {"error": {"message": "thinking_level MEDIUM is not supported", "status": "X"}})
    c, models = _client([err, _response("ok")])
    assert c.generate_text("s", "u") == "ok"
    assert models.calls[1]["config"].thinking_config is None


def test_missing_key_gives_clear_error(monkeypatch):
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GENAI_USE_VERTEXAI"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(LLMError, match="No LLM credentials"):
        GoogleLLM(model="m", api_key=None, effort="medium", max_tokens=10)


def test_get_llm_selects_google_from_env(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "google")
    monkeypatch.setenv("LLM_MODEL", "")
    monkeypatch.setenv("LLM_API_KEY", "test-key-not-real")
    client = llm_mod.get_llm()
    assert isinstance(client, GoogleLLM) and client.model == "gemini-3.5-flash-lite"


def test_daily_quota_gives_up_instead_of_waiting_hours():
    daily = errors.APIError(429, {"error": {"message": "quota", "status": "RESOURCE_EXHAUSTED", "details": [
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "63706s"}]}})
    c, models = _client([daily])
    with pytest.raises(LLMError, match="daily limit"):
        c.generate_text("s", "u")
    assert c.sleeps == [] and len(models.calls) == 1


@pytest.mark.parametrize("library", ["httpx", "httpx2"])
def test_network_failure_is_retried_once_then_reported(library):
    """Regression: the SDK moved to httpx2, whose errors were not caught, so a dropped connection became a 500."""
    dropped = pytest.importorskip(library).RemoteProtocolError("Server disconnected without sending a response.")
    c, _ = _client([dropped, _response("ok")])
    assert c.generate_text("s", "u") == "ok"
    c, models = _client([dropped, dropped])
    with pytest.raises(LLMError, match="network error"):
        c.generate_text("s", "u")
    assert len(models.calls) == 2
