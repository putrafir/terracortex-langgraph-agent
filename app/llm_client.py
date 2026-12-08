"""
llm_client.py — Clean Google GenAI SDK Client Wrapper for TerraCortex Neuro-Symbolic Agent.
- Default model: gemini-3.5-flash-lite (override via GEMINI_MODEL env var)
- Strict Pydantic Structured Output (temperature=0.0) via response_schema
- Exponential backoff retry on transient HTTP 429 / 503 errors
- Fail-loud error handling (raises LLMClientError instead of silent swallowing)
- Injectable mock handler for deterministic unit tests & CI without network calls
"""

import json
import logging
import os
import re
import threading
import time
from typing import Any, Callable, Dict, Optional, Type, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

_GENAI_CLIENT: Any = None
_MOCK_LLM_HANDLER: Optional[Callable[[str, Optional[Type[BaseModel]], Dict[str, Any]], Any]] = None
_RPM_LOCK = threading.Lock()
_LAST_REQUEST_TS: float = 0.0
_RPM_LIMIT: float = float(os.environ.get("GEMINI_RPM_LIMIT", "0") or "0")


def set_rpm_limit(rpm: float) -> None:
    """Configure a thread-safe client-side requests-per-minute ceiling (0 = disabled)."""
    global _RPM_LIMIT
    _RPM_LIMIT = max(0.0, float(rpm))


def _wait_for_rate_limit() -> None:
    global _LAST_REQUEST_TS
    if _RPM_LIMIT <= 0.0:
        return
    min_interval = 60.0 / _RPM_LIMIT
    with _RPM_LOCK:
        now = time.monotonic()
        wait = (_LAST_REQUEST_TS + min_interval) - now
        if wait > 0.0:
            time.sleep(wait)
        _LAST_REQUEST_TS = time.monotonic()


def _parse_retry_delay_seconds(exc: Exception, attempt: int) -> float:
    """Extracts server-requested retry delay from Gemini 429 errors if present."""
    msg = str(exc)
    m = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, flags=re.IGNORECASE)
    if m:
        return min(65.0, float(m.group(1)) + 2.0)
    m2 = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", msg, flags=re.IGNORECASE)
    if m2:
        return min(65.0, float(m2.group(1)) + 2.0)
    return float(min(30, 2 ** (attempt - 1)))


class LLMClientError(RuntimeError):
    """Raised when Gemini structured or text generation fails after retries."""


class DailyQuotaExhaustedError(LLMClientError):
    """Raised when Gemini Free Tier daily request quota (RPD) is exhausted."""


def get_configured_model(override: Optional[str] = None) -> str:
    if override and override.strip():
        return override.strip()
    return os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL


def set_mock_llm_handler(
    handler: Optional[Callable[[str, Optional[Type[BaseModel]], Dict[str, Any]], Any]]
) -> None:
    """Inject a mock LLM handler for deterministic offline unit tests (pass None to clear)."""
    global _MOCK_LLM_HANDLER
    _MOCK_LLM_HANDLER = handler


def get_mock_llm_handler() -> Optional[Callable[[str, Optional[Type[BaseModel]], Dict[str, Any]], Any]]:
    return _MOCK_LLM_HANDLER


def _get_genai_client() -> Any:
    global _GENAI_CLIENT
    if _GENAI_CLIENT is not None:
        return _GENAI_CLIENT

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise LLMClientError(
            "GEMINI_API_KEY / GOOGLE_API_KEY is not set in environment. "
            "Configure .env or pass allow_offline_fallback=True for non-experimental fallback."
        )

    from google import genai

    _GENAI_CLIENT = genai.Client(api_key=api_key)
    return _GENAI_CLIENT


def _is_daily_quota_error(exc: Exception) -> bool:
    msg = str(exc)
    return "PerDay" in msg or "RequestsPerDay" in msg or "Daily" in msg and "429" in msg


def _is_retryable_error(exc: Exception) -> bool:
    if _is_daily_quota_error(exc):
        return False
    msg = str(exc).upper()
    retry_tokens = ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED", "RATE LIMIT")
    return any(tok in msg for tok in retry_tokens)


def _strip_code_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if "```json" in text:
        text = text.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in text:
        text = text.split("```", 1)[1].split("```", 1)[0].strip()
    elif "{" in text and "}" in text:
        text = text[text.find("{") : text.rfind("}") + 1].strip()
    return text


def generate_structured(
    prompt: str,
    schema_cls: Type[T],
    *,
    temperature: float = 0.0,
    model: Optional[str] = None,
    max_retries: int = 5,
    call_context: Optional[Dict[str, Any]] = None,
) -> T:
    """
    Calls Gemini with strict Pydantic Structured Output (JSON schema enforced).
    Raises LLMClientError on failure so scientific benchmarks never silently fall back.
    """
    if _MOCK_LLM_HANDLER is not None:
        raw = _MOCK_LLM_HANDLER(prompt, schema_cls, call_context or {})
        if isinstance(raw, schema_cls):
            return raw
        if isinstance(raw, BaseModel):
            return schema_cls.model_validate(raw.model_dump())
        if isinstance(raw, dict):
            return schema_cls.model_validate(raw)
        if isinstance(raw, str):
            return schema_cls.model_validate_json(_strip_code_fences(raw))
        raise LLMClientError(f"Mock LLM handler returned unsupported type: {type(raw)}")

    from google.genai import types

    client = _get_genai_client()
    model_name = get_configured_model(model)
    last_exc: Optional[Exception] = None

    for attempt in range(1, max_retries + 1):
        try:
            _wait_for_rate_limit()
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    response_mime_type="application/json",
                    response_schema=schema_cls,
                ),
            )
            parsed = getattr(resp, "parsed", None)
            if isinstance(parsed, schema_cls):
                return parsed
            if isinstance(parsed, BaseModel):
                return schema_cls.model_validate(parsed.model_dump())
            if isinstance(parsed, dict):
                return schema_cls.model_validate(parsed)

            raw_text = getattr(resp, "text", None) or ""
            if not raw_text.strip():
                raise LLMClientError(f"Empty structured response from model '{model_name}'")
            cleaned = _strip_code_fences(raw_text)
            return schema_cls.model_validate(json.loads(cleaned))
        except Exception as exc:
            last_exc = exc
            if _is_daily_quota_error(exc):
                logger.warning("Gemini daily quota (RPD) exhausted on model '%s'. Stopping cleanly.", model_name)
                raise DailyQuotaExhaustedError(f"Daily quota exhausted ({model_name}): {exc}") from exc
            if attempt < max_retries and _is_retryable_error(exc):
                backoff_s = _parse_retry_delay_seconds(exc, attempt)
                logger.warning(
                    "Gemini transient error on attempt %d/%d (%s). Retrying in %.1fs...",
                    attempt,
                    max_retries,
                    type(exc).__name__,
                    backoff_s,
                )
                time.sleep(backoff_s)
                continue
            logger.error("Gemini structured call failed on model '%s': %s", model_name, exc)
            raise LLMClientError(f"Gemini structured call failed ({model_name}): {exc}") from exc

    raise LLMClientError(f"Gemini structured call exhausted retries ({model_name}): {last_exc}")


def generate_text(
    prompt: str,
    *,
    temperature: float = 0.2,
    model: Optional[str] = None,
    max_retries: int = 2,
    call_context: Optional[Dict[str, Any]] = None,
) -> str:
    """Calls Gemini for conversational Copilot Q&A text responses."""
    if _MOCK_LLM_HANDLER is not None:
        raw = _MOCK_LLM_HANDLER(prompt, None, call_context or {})
        return str(raw)

    from google.genai import types

    client = _get_genai_client()
    model_name = get_configured_model(model)
    last_exc: Optional[Exception] = None

    for attempt in range(1, max_retries + 1):
        try:
            _wait_for_rate_limit()
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=temperature),
            )
            text = (getattr(resp, "text", None) or "").strip()
            if not text:
                raise LLMClientError(f"Empty text response from model '{model_name}'")
            return text
        except Exception as exc:
            last_exc = exc
            if _is_daily_quota_error(exc):
                logger.warning("Gemini daily quota (RPD) exhausted on model '%s'. Stopping cleanly.", model_name)
                raise DailyQuotaExhaustedError(f"Daily quota exhausted ({model_name}): {exc}") from exc
            if attempt < max_retries and _is_retryable_error(exc):
                time.sleep(float(2 ** (attempt - 1)))
                continue
            logger.error("Gemini text call failed on model '%s': %s", model_name, exc)
            raise LLMClientError(f"Gemini text call failed ({model_name}): {exc}") from exc

    raise LLMClientError(f"Gemini text call exhausted retries ({model_name}): {last_exc}")
