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
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Optional, Type, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = "qwen3:4b"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"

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
    return (
        os.environ.get("LLM_MODEL", "").strip()
        or DEFAULT_MODEL
    )


def get_llm_provider() -> str:
    """Defaults to local Ollama / OpenAI-compatible provider (Qwen3-4B)."""
    explicit = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if explicit == "gemini":
        return "gemini"
    return "openai_compat"


def _is_local_ollama(base_url: str) -> bool:
    low = base_url.lower()
    return ("127.0.0.1:11434" in low) or ("localhost:11434" in low)


def _ollama_native_chat(
    prompt: str,
    *,
    base_url: str,
    model_name: str,
    temperature: float,
    json_schema: Optional[Dict[str, Any]] = None,
) -> str:
    """Calls local Ollama /api/chat with think=False and native JSON Schema grammar enforcement."""
    root = re.sub(r"/v1/?$", "", base_url.rstrip("/"))
    endpoint = f"{root}/api/chat"
    system_msg = (
        "You are a precise industrial reliability AI. Respond ONLY with a valid JSON object matching the required schema."
        if json_schema is not None
        else "You are TerraCortex Operations Copilot, an expert mining equipment reliability engineer."
    )
    body: Dict[str, Any] = {
        "model": model_name,
        "stream": False,
        "think": os.environ.get("OLLAMA_THINK", "false").strip().lower() == "true",
        "options": {"temperature": temperature, "num_ctx": 4096},
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": prompt},
        ],
    }
    if json_schema is not None:
        body["format"] = json_schema

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    # Bypass any system HTTP proxy when talking to local Ollama
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=180.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = str(data.get("message", {}).get("content", ""))
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)
    if "</think>" in content:
        content = content.split("</think>", 1)[1]
    content = content.strip()
    if not content:
        raise LLMClientError(f"Empty Ollama response from model '{model_name}'")
    return content


def _openai_compat_chat(
    prompt: str,
    *,
    model_name: str,
    temperature: float,
    json_schema: Optional[Dict[str, Any]] = None,
    max_retries: int = 5,
) -> str:
    """Calls any OpenAI-compatible Chat Completions API (Groq, OpenRouter, DashScope Qwen, Ollama)."""
    base_url = os.environ.get("OPENAI_BASE_URL", DEFAULT_OLLAMA_BASE_URL).strip().rstrip("/")
    if _is_local_ollama(base_url):
        return _ollama_native_chat(
            prompt,
            base_url=base_url,
            model_name=model_name,
            temperature=temperature,
            json_schema=json_schema,
        )

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key and "localhost" not in base_url and "127.0.0.1" not in base_url:
        raise LLMClientError("OPENAI_API_KEY is not set for openai_compat provider.")

    endpoint = f"{base_url}/chat/completions"
    system_msg = (
        "You are a precise industrial reliability AI. Respond ONLY with a valid JSON object "
        f"strictly conforming to this JSON schema:\n{json.dumps(json_schema)}"
        if json_schema is not None
        else "You are TerraCortex Operations Copilot, an expert mining equipment reliability engineer."
    )

    body: Dict[str, Any] = {
        "model": model_name,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": prompt},
        ],
    }
    if json_schema is not None:
        body["response_format"] = {"type": "json_object"}
    # Disable verbose <think> tokens on Qwen3/Groq to preserve TPM/TPD budget & latency
    if "groq.com" in base_url and "qwen3" in model_name.lower():
        body["reasoning_effort"] = os.environ.get("QWEN_REASONING_EFFORT", "none")

    headers = {
        "Content-Type": "application/json",
        "User-Agent": "TerraCortex-Agent/2.0",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_exc: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            _wait_for_rate_limit()
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(body).encode("utf-8"),
                method="POST",
                headers=headers,
            )
            with urllib.request.urlopen(req, timeout=60.0) as resp:
                rem_tokens = resp.headers.get("x-ratelimit-remaining-tokens")
                reset_tokens = resp.headers.get("x-ratelimit-reset-tokens")
                data = json.loads(resp.read().decode("utf-8"))
            # Proactive TPM guard: if remaining tokens < 2400, pause until bucket refills
            if rem_tokens is not None:
                try:
                    if int(rem_tokens) < 2400 and reset_tokens:
                        wait_s = _parse_duration_seconds(reset_tokens)
                        if wait_s and wait_s > 0.0:
                            time.sleep(min(62.0, wait_s + 1.0))
                except ValueError:
                    pass
            content = data["choices"][0]["message"]["content"]
            # Strip <think>...</think> blocks if model emits reasoning tags (e.g. Qwen3)
            content = re.sub(r"<think>.*?</think>", "", str(content), flags=re.DOTALL).strip()
            if not content:
                raise LLMClientError(f"Empty response from model '{model_name}'")
            return content
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            retry_after_hdr = exc.headers.get("retry-after") if exc.headers else None
            wrapped = LLMClientError(f"HTTP {exc.code}: {err_body}")
            last_exc = wrapped
            if _is_daily_quota_error(wrapped):
                raise DailyQuotaExhaustedError(f"Daily quota exhausted ({model_name}): {err_body}") from exc
            if attempt < max_retries and (exc.code in (429, 500, 502, 503, 504)):
                backoff_s = (
                    min(65.0, float(retry_after_hdr) + 1.5)
                    if retry_after_hdr and retry_after_hdr.replace(".", "", 1).isdigit()
                    else _parse_retry_delay_seconds(wrapped, attempt)
                )
                logger.warning("OpenAI-compat transient HTTP %d on attempt %d/%d. Retrying in %.1fs...", exc.code, attempt, max_retries, backoff_s)
                time.sleep(backoff_s)
                continue
            raise wrapped from exc
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries and _is_retryable_error(exc):
                backoff_s = _parse_retry_delay_seconds(exc, attempt)
                time.sleep(backoff_s)
                continue
            raise LLMClientError(f"OpenAI-compat call failed ({model_name}): {exc}") from exc

    raise LLMClientError(f"OpenAI-compat call exhausted retries ({model_name}): {last_exc}")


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
    low = msg.lower()
    return (
        "perday" in low
        or "requestsperday" in low
        or "requests per day" in low
        or "tokens per day" in low
        or "(rpd)" in low
        or "(tpd)" in low
        or ("daily" in low and "429" in low)
    )


def _parse_duration_seconds(text: str) -> Optional[float]:
    """Parses Groq/Google duration strings like '45.454s', '1m12.5s', '6h39m6s'."""
    if not text:
        return None
    total = 0.0
    matched = False
    for val, unit in re.findall(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)", text.strip(), flags=re.IGNORECASE):
        matched = True
        v = float(val)
        u = unit.lower()
        if u == "ms":
            total += v / 1000.0
        elif u == "s":
            total += v
        elif u == "m":
            total += v * 60.0
        elif u == "h":
            total += v * 3600.0
    return total if matched else None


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

    if get_llm_provider() == "openai_compat":
        model_name = get_configured_model(model)
        raw_text = _openai_compat_chat(
            prompt,
            model_name=model_name,
            temperature=temperature,
            json_schema=schema_cls.model_json_schema(),
            max_retries=max_retries,
        )
        cleaned = _strip_code_fences(raw_text)
        return schema_cls.model_validate(json.loads(cleaned))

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

    if get_llm_provider() == "openai_compat":
        model_name = get_configured_model(model)
        return _openai_compat_chat(
            prompt,
            model_name=model_name,
            temperature=temperature,
            json_schema=None,
            max_retries=max_retries,
        )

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
