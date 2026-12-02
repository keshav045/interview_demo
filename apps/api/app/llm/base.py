"""LLM provider protocol, errors, result model, and schema-validated generation."""

import json
import re
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from app.core.logging import get_logger

logger = get_logger("app.llm.base")

T = TypeVar("T", bound=BaseModel)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


class LLMError(Exception):
    """Base error for LLM layer failures."""


class LLMRetryableError(LLMError):
    """Transient timeout or 429/5xx error eligible for backoff retry."""


class LLMProviderError(LLMError):
    """Non-retryable provider or transport error."""


class LLMOutputError(LLMError):
    """Raised when LLM output fails JSON parsing or Pydantic validation after repair."""


class LLMUnavailableError(LLMError):
    """Raised when configured LLM provider fails and no real fallback succeeds."""


class LLMQuotaError(LLMUnavailableError):
    """A cloud provider budget is exhausted and requests must wait for a reset."""


class PrivacyViolationError(LLMError):
    """Raised when PRIVACY_MODE=local blocks a non-localhost LLM call."""


class LLMResult(BaseModel):
    """Normalized response returned by every LLMProvider implementation."""

    text: str
    model: str
    provider: str = "unknown"
    usage: dict[str, int] = {}
    latency_ms: float = 0.0
    repaired: bool = False
    finish_reason: str | None = None


class LLMProvider(Protocol):
    """Protocol implemented by Mock, Ollama, OpenAICompat providers and LLMRouter."""

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 800,
        timeout_s: float | None = None,
    ) -> LLMResult:
        """Generate text or JSON matching optional schema from chat messages."""
        ...


def extract_json_payload(raw_text: str) -> str:
    """Strip markdown code fences if present and return trimmed JSON text."""
    stripped = raw_text.strip()
    match = _JSON_FENCE_RE.search(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def _message_char_count(messages: list[dict[str, str]]) -> int:
    return sum(len(m.get("content", "")) for m in messages)


def generate_model(
    model_cls: type[T],
    provider: LLMProvider,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.0,
    max_tokens: int = 800,
    timeout_s: float | None = None,
    use_json_schema: bool = True,
    prompt_version: str = "v1",
    request_id: str = "-",
) -> tuple[T, LLMResult]:
    """Generate and validate JSON output against a Pydantic model, with one repair retry."""
    schema = model_cls.model_json_schema() if use_json_schema else None
    prompt_chars = _message_char_count(messages)

    result = provider.generate(
        messages,
        json_schema=schema,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout_s=timeout_s,
    )

    try:
        cleaned = extract_json_payload(result.text)
        parsed = model_cls.model_validate_json(cleaned)
        result.repaired = False
        logger.info(
            "llm_structured_success",
            request_id=request_id,
            provider=result.provider,
            model=result.model,
            prompt_version=prompt_version,
            prompt_chars=prompt_chars,
            response_chars=len(result.text),
            latency_ms=result.latency_ms,
            repaired=False,
        )
        return parsed, result
    except (json.JSONDecodeError, ValidationError, ValueError) as first_err:
        repair_messages = [
            *messages,
            {"role": "assistant", "content": result.text},
            {
                "role": "user",
                "content": (
                    "Your previous response was invalid JSON or failed schema validation: "
                    f"{first_err}. Output ONLY valid JSON matching the requested schema."
                ),
            },
        ]
        retry_result = provider.generate(
            repair_messages,
            json_schema=schema,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
        )
        try:
            cleaned_retry = extract_json_payload(retry_result.text)
            parsed_retry = model_cls.model_validate_json(cleaned_retry)
            retry_result.repaired = True
            logger.info(
                "llm_structured_success",
                request_id=request_id,
                model=retry_result.model,
                prompt_version=prompt_version,
                prompt_chars=_message_char_count(repair_messages),
                response_chars=len(retry_result.text),
                latency_ms=retry_result.latency_ms,
                repaired=True,
            )
            return parsed_retry, retry_result
        except (json.JSONDecodeError, ValidationError, ValueError) as second_err:
            logger.warning(
                "llm_structured_failed",
                request_id=request_id,
                model=retry_result.model,
                prompt_version=prompt_version,
                prompt_chars=_message_char_count(repair_messages),
                response_chars=len(retry_result.text),
            )
            raise LLMOutputError(
                f"LLM output failed validation for {model_cls.__name__} after repair: {second_err}"
            ) from second_err
