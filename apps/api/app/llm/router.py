"""LLM router with role splits, timeouts, circuit breaker, local host guard, and strict fallback rules."""

import time
from collections.abc import Callable
from functools import lru_cache
from typing import Any

from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.config import Settings, get_settings, is_allowed_local_llm_url
from app.core.logging import get_logger
from app.core.observability import emit_llm_observability_span
from app.llm.base import (
    LLMError,
    LLMProvider,
    LLMQuotaError,
    LLMResult,
    LLMRetryableError,
    LLMUnavailableError,
    PrivacyViolationError,
)
from app.llm.mock import MockProvider
from app.llm.ollama import OllamaProvider
from app.llm.online import OnlineChatProvider, get_online_provider
from app.llm.openai_compat import OpenAICompatProvider

logger = get_logger("app.llm.router")


class CircuitBreaker:
    """Opens after N consecutive failures and allows a half-open retry after cooldown."""

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout_s: float = 60.0,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self._time_fn = time_fn
        self.consecutive_failures = 0
        self.opened_at: float | None = None

    def allow_request(self) -> bool:
        """Return True if primary provider may be called."""
        if self.opened_at is None:
            return True
        if (self._time_fn() - self.opened_at) >= self.recovery_timeout_s:
            return True
        return False

    def record_success(self) -> None:
        """Reset failure count and close the circuit."""
        self.consecutive_failures = 0
        self.opened_at = None

    def record_failure(self) -> None:
        """Increment consecutive failures and open circuit once threshold is reached."""
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.failure_threshold:
            self.opened_at = self._time_fn()


class LLMRouter:
    """Routes LLM requests with retries, circuit breaker, real/explicit fallback, and privacy checks."""

    def __init__(
        self,
        primary: LLMProvider,
        fallback: LLMProvider | None = None,
        *,
        privacy_mode: str = "local",
        local_llm_hosts: str = "localhost,127.0.0.1,::1",
        primary_base_url: str | None = None,
        fallback_base_url: str | None = None,
        default_timeout_s: float = 30.0,
        retry_attempts: int = 3,
        wait_min_s: float = 0.1,
        wait_max_s: float = 1.0,
        circuit_breaker: CircuitBreaker | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.privacy_mode = privacy_mode
        self.local_llm_hosts = local_llm_hosts
        self.primary_base_url = primary_base_url
        self.fallback_base_url = fallback_base_url
        self.default_timeout_s = default_timeout_s
        self.retry_attempts = retry_attempts
        self.wait_min_s = wait_min_s
        self.wait_max_s = wait_max_s
        self.circuit_breaker = circuit_breaker or CircuitBreaker()
        self.settings = settings
        self.provider_name = str(getattr(primary, "provider_name", "unknown"))
        self.last_provider = self.provider_name
        self.last_model = str(getattr(primary, "model", getattr(primary, "model_name", "unknown")))

    def _enforce_privacy(self, provider: LLMProvider, base_url: str | None) -> None:
        if self.privacy_mode != "local":
            return
        if isinstance(provider, MockProvider):
            return
        url = str(base_url or getattr(provider, "base_url", "") or "")
        if not is_allowed_local_llm_url(url, self.local_llm_hosts):
            raise PrivacyViolationError(
                f"PRIVACY_MODE=local blocks non-local LLM endpoint '{url}'"
            )

    def _call_with_retry(
        self,
        provider: LLMProvider,
        messages: list[dict[str, str]],
        *,
        json_schema: dict[str, Any] | None,
        temperature: float,
        max_tokens: int,
        timeout_s: float,
    ) -> LLMResult:
        for attempt in Retrying(
            retry=retry_if_exception_type(LLMRetryableError),
            stop=stop_after_attempt(self.retry_attempts),
            wait=wait_exponential(multiplier=self.wait_min_s, max=self.wait_max_s),
            reraise=True,
        ):
            with attempt:
                if self.settings is not None and self.settings.llm_mode == "online":
                    from app.services.provider_meter import metered_call
                    return metered_call(
                        self.settings, str(getattr(provider, "provider_name", "unknown")),
                        str(getattr(provider, "model", "unknown")), messages, json_schema, max_tokens,
                        lambda: provider.generate(messages, json_schema=json_schema, temperature=temperature,
                                                  max_tokens=max_tokens, timeout_s=timeout_s),
                    )
                return provider.generate(
                    messages,
                    json_schema=json_schema,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout_s=timeout_s,
                )
        raise LLMRetryableError("Retry loop terminated unexpectedly")

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 800,
        timeout_s: float | None = None,
    ) -> LLMResult:
        """Execute LLM request on primary, failing with LLMUnavailableError if no fallback exists."""
        self._enforce_privacy(self.primary, self.primary_base_url)
        prompt_chars = sum(len(m.get("content", "")) for m in messages)
        effective_timeout = self.default_timeout_s if timeout_s is None else timeout_s

        if self.circuit_breaker.allow_request():
            try:
                result = self._call_with_retry(
                    self.primary,
                    messages,
                    json_schema=json_schema,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout_s=effective_timeout,
                )
                self.circuit_breaker.record_success()
                self.last_provider = result.provider
                self.last_model = result.model
                logger.info(
                    "llm_call",
                    provider=result.provider,
                    model=result.model,
                    prompt_chars=prompt_chars,
                    response_chars=len(result.text),
                    latency_ms=result.latency_ms,
                    total_tokens=result.usage.get("total_tokens"),
                    finish_reason=result.finish_reason,
                    used_fallback=False,
                )
                if self.settings is not None:
                    emit_llm_observability_span(
                        self.settings,
                        name="llm_router_primary",
                        model=result.model,
                        prompt_version="router",
                        latency_ms=result.latency_ms,
                        usage=result.usage,
                    )
                return result
            except LLMError as exc:
                if not isinstance(exc, LLMQuotaError):
                    self.circuit_breaker.record_failure()
                logger.warning(
                    "llm_primary_failed",
                    error_type=type(exc).__name__,
                    failures=self.circuit_breaker.consecutive_failures,
                )
                if self.fallback is None:
                    if isinstance(exc, LLMQuotaError):
                        raise
                    raise LLMUnavailableError(f"Primary LLM failed and no fallback is configured: {exc}") from exc
        else:
            logger.warning("llm_circuit_open", used_fallback=self.fallback is not None)
            if self.fallback is None:
                raise LLMUnavailableError("LLM primary circuit breaker is open and no fallback is configured")

        assert self.fallback is not None
        self._enforce_privacy(self.fallback, self.fallback_base_url)
        try:
            fb_result = self._call_with_retry(
                self.fallback,
                messages,
                json_schema=json_schema,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_s=effective_timeout,
            )
        except LLMError as exc:
            raise LLMUnavailableError(f"Fallback LLM failed: {exc}") from exc
        self.last_provider = fb_result.provider
        self.last_model = fb_result.model
        logger.info(
            "llm_call",
            provider=fb_result.provider,
            model=fb_result.model,
            prompt_chars=prompt_chars,
            response_chars=len(fb_result.text),
            latency_ms=fb_result.latency_ms,
            total_tokens=fb_result.usage.get("total_tokens"),
            finish_reason=fb_result.finish_reason,
            used_fallback=True,
        )
        if self.settings is not None:
            emit_llm_observability_span(
                self.settings,
                name="llm_router_fallback",
                model=fb_result.model,
                prompt_version="router",
                latency_ms=fb_result.latency_ms,
                usage=fb_result.usage,
            )
        return fb_result


def _build_provider_instance(
    name: str,
    settings: Settings,
    *,
    role: str,
    model_override: str | None = None,
    base_url_override: str | None = None,
    api_key_override: str | None = None,
) -> tuple[LLMProvider, str | None]:
    model_name = model_override or settings.resolve_role_model(role)
    timeout_s = settings.resolve_role_timeout(role)
    if name == "mock":
        return MockProvider(), None
    if name == "ollama":
        url = base_url_override or settings.resolve_role_base_url(role) or "http://localhost:11434"
        return (
            OllamaProvider(
                base_url=url,
                model=model_name or "qwen2.5:1.5b",
                num_ctx=settings.ollama_num_ctx,
                keep_alive=settings.ollama_keep_alive,
                default_timeout_s=timeout_s,
            ),
            url,
        )
    if name == "openai_compat":
        url = base_url_override or settings.resolve_role_base_url(role)
        api_key = api_key_override if api_key_override is not None else settings.resolve_role_api_key(role)
        return (
            OpenAICompatProvider(
                base_url=url,
                api_key=api_key,
                model=model_name or "llama-3.1-8b-instant",
                default_timeout_s=timeout_s,
            ),
            url,
        )
    raise ValueError(f"Unsupported LLM provider: {name}")


@lru_cache(maxsize=16)
def _online_circuit_breaker(provider: OnlineChatProvider) -> CircuitBreaker:
    return CircuitBreaker()


def build_llm_router(
    settings: Settings | None = None,
    *,
    role: str = "interviewer",
) -> LLMRouter:
    """Create configured LLMRouter enforcing role splits and zero silent mock fallback."""
    cfg = settings or get_settings()
    if cfg.llm_mode == "online":
        cfg.validate_online_llm()
        online_primary = get_online_provider(
            cfg.online_provider, cfg.resolve_role_api_key(role), cfg.resolve_role_model(role),
        )
        backup = cfg.backup_model.strip()
        online_fallback = (
            get_online_provider("openrouter", cfg.openrouter_api_key.strip(), backup)
            if role == "interviewer" and backup
            else None
        )
        return LLMRouter(
            online_primary,
            fallback=online_fallback,
            privacy_mode=cfg.privacy_mode,
            default_timeout_s=cfg.resolve_role_timeout(role),
            retry_attempts=2,
            circuit_breaker=_online_circuit_breaker(online_primary),
            settings=cfg,
        )

    primary_name = cfg.resolve_role_provider(role)
    primary, primary_url = _build_provider_instance(primary_name, cfg, role=role)

    fallback: LLMProvider | None = None
    fallback_url: str | None = None

    fb_prov = cfg.llm_fallback_provider.strip().lower()
    fb_model = cfg.llm_fallback_model.strip()

    if fb_model:
        target_fb_prov = fb_prov if fb_prov in ("ollama", "openai_compat") else primary_name
        if target_fb_prov != "mock":
            fallback, fallback_url = _build_provider_instance(
                target_fb_prov, cfg, role=role, model_override=fb_model
            )
    elif fb_prov in ("ollama", "openai_compat"):
        fallback, fallback_url = _build_provider_instance(fb_prov, cfg, role=role)
    elif not cfg.is_prod and cfg.allow_mock_fallback:
        fallback, fallback_url = MockProvider(), None

    return LLMRouter(
        primary=primary,
        fallback=fallback,
        privacy_mode=cfg.privacy_mode,
        local_llm_hosts=cfg.local_llm_hosts,
        primary_base_url=primary_url,
        fallback_base_url=fallback_url,
        default_timeout_s=cfg.resolve_role_timeout(role),
        settings=cfg,
    )
