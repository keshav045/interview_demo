"""Pinned cloud providers for the online interview stack."""

import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
from math import isfinite
from threading import Lock
from typing import Any

import httpx

from app.config import (
    GEMINI_BASE_URL,
    GROQ_BASE_URL,
    NVIDIA_BASE_URL,
    ONLINE_PROVIDER_BASE_URLS,
    ONLINE_ROLES,
    OPENROUTER_BASE_URL,
    Settings,
)
from app.llm.base import LLMQuotaError, LLMResult, LLMUnavailableError
from app.llm.openai_compat import OpenAICompatProvider

_PROVIDER_DISPLAY_NAMES = {
    "groq": "Groq",
    "openrouter": "OpenRouter",
    "gemini": "Gemini",
    "nvidia": "NVIDIA",
}


def _retry_after_seconds(value: str) -> float:
    try:
        delay = float(value)
    except ValueError:
        try:
            reset = parsedate_to_datetime(value)
            if reset.tzinfo is None:
                reset = reset.replace(tzinfo=timezone.utc)
            delay = (reset - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return 60.0
    return max(1.0, delay) if isfinite(delay) else 60.0


class OnlineChatProvider(OpenAICompatProvider):
    """Uses fixed endpoints and backs off for the provider's requested quota window."""

    def __init__(self, provider_name: str, api_key: str, model: str) -> None:
        base_url = ONLINE_PROVIDER_BASE_URLS.get(provider_name, OPENROUTER_BASE_URL)
        super().__init__(base_url, api_key, model)
        self.provider_name = provider_name
        self._lock = Lock()
        self._cooldown_until = 0.0

    def _configure_payload(self, payload: dict[str, Any], json_schema: dict[str, Any] | None) -> None:
        if self.provider_name == "groq":
            payload["service_tier"] = "on_demand"
            payload["reasoning_effort"] = "none" if self.model.startswith("qwen/") else "low"
            payload["max_completion_tokens"] = payload.pop("max_tokens")
            if json_schema is not None:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "interviewx_result", "strict": False, "schema": json_schema},
                }
        elif self.provider_name in {"gemini", "nvidia"}:
            if json_schema is not None:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "interviewx_result", "strict": False, "schema": json_schema},
                }
        elif self.provider_name == "openrouter":
            super()._configure_payload(payload, json_schema)
            payload["provider"] = {
                "max_price": {"prompt": 0, "completion": 0, "request": 0},
                "require_parameters": True,
            }
        else:
            super()._configure_payload(payload, json_schema)

    def _check_response(self, response: httpx.Response) -> None:
        if response.status_code == 429:
            delay = _retry_after_seconds(response.headers.get("Retry-After", ""))
            with self._lock:
                self._cooldown_until = max(self._cooldown_until, time.monotonic() + delay)
            raise LLMQuotaError(f"{self.provider_name} quota exhausted. Try again later.")
        super()._check_response(response)

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 800,
        timeout_s: float | None = None,
    ) -> LLMResult:
        with self._lock:
            if time.monotonic() < self._cooldown_until:
                raise LLMQuotaError(f"{self.provider_name} quota exhausted. Try again later.")
        return super().generate(
            messages, json_schema=json_schema, temperature=temperature,
            max_tokens=max_tokens, timeout_s=timeout_s,
        )


@lru_cache(maxsize=16)
def get_online_provider(provider: str, api_key: str, model: str) -> OnlineChatProvider:
    """Share quota cooldowns across request-scoped routers using the same cloud model."""
    return OnlineChatProvider(provider, api_key, model)


def _list_model_ids(base_url: str, api_key: str) -> set[str]:
    provider_by_url = {
        GROQ_BASE_URL: "Groq",
        OPENROUTER_BASE_URL: "OpenRouter",
        GEMINI_BASE_URL: "Gemini",
        NVIDIA_BASE_URL: "NVIDIA",
    }
    provider = provider_by_url.get(base_url, "Online LLM")
    try:
        response = httpx.get(
            f"{base_url}/models", headers={"Authorization": f"Bearer {api_key}"}, timeout=5.0,
        )
        response.raise_for_status()
        ids = set()
        for model in response.json()["data"]:
            if not model.get("active", True):
                continue
            mid = str(model["id"])
            if base_url == GEMINI_BASE_URL:
                mid = mid.removeprefix("models/")
            ids.add(mid)
        return ids
    except (httpx.HTTPError, AttributeError, KeyError, TypeError, ValueError) as exc:
        raise LLMUnavailableError(f"Could not verify {provider} model availability") from exc


def check_online_models(settings: Settings) -> None:
    """Verify that the provider catalogs contain the configured models."""
    settings.validate_online_llm()
    prov = settings.online_provider
    label = _PROVIDER_DISPLAY_NAMES.get(prov, prov.title())
    base_url = ONLINE_PROVIDER_BASE_URLS[prov]
    expected = {settings.resolve_role_model(role) for role in ONLINE_ROLES}
    available = _list_model_ids(base_url, settings.resolve_role_api_key())
    if prov == "openrouter" and "openrouter/free" in expected and "openrouter/free" not in available:
        expected = expected - {"openrouter/free"}
    missing = expected - available
    if missing:
        raise LLMUnavailableError(f"Missing {label} models: {', '.join(sorted(missing))}")
    backup = settings.backup_model.strip()
    if backup and backup not in _list_model_ids(OPENROUTER_BASE_URL, settings.openrouter_api_key.strip()):
        raise LLMUnavailableError(f"Missing OpenRouter model: {backup}")
