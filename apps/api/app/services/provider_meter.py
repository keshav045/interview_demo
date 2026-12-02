"""Reserve cloud capacity before dispatch and persist measured token usage."""

import json
import math
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from sqlalchemy import Engine, Table

from app.config import Settings
from app.db.models import ProviderQuotaBucket, ProviderUsage
from app.db.session import create_db_engine, create_session_factory
from app.llm.base import LLMQuotaError, LLMResult
from app.services.quota_jobs import (
    QuotaExceededError,
    QuotaPolicy,
    record_provider_usage,
    release_provider_reservation,
    reserve_provider_request,
)


def _quota_engine(settings: Settings) -> Engine:
    """Use Postgres directly in hosted deployments; isolate SQLite quota ledger locally."""
    if not settings.database_url.startswith("sqlite"):
        engine = create_db_engine(settings)
    else:
        directory = Path(settings.storage_dir).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        meter_cfg = settings.model_copy(
            update={"database_url": f"sqlite:///{(directory / 'provider-quota.db').as_posix()}"}
        )
        engine = create_db_engine(meter_cfg)
    cast(Table, ProviderQuotaBucket.__table__).create(engine, checkfirst=True)
    cast(Table, ProviderUsage.__table__).create(engine, checkfirst=True)
    return engine


def metered_speech_call(
    settings: Settings,
    model: str,
    duration_s: float,
    dispatch: Callable[[], dict[str, Any]],
    *,
    provider: str = "groq-speech",
    policies: list[QuotaPolicy] | None = None,
) -> dict[str, Any]:
    """Persist each cloud STT request and audio-second reservation before dispatch."""
    engine = _quota_engine(settings)
    seconds = max(10, math.ceil(duration_s))
    active_policies = policies or [
        QuotaPolicy(60, 20, 7200),
        QuotaPolicy(3600, 2000, 7200),
        QuotaPolicy(86400, 2000, 28800),
    ]
    with create_session_factory(engine)() as db:
        try:
            usage = reserve_provider_request(
                db, provider=provider, model=model, task="transcription-audio-seconds",
                idempotency_key=uuid.uuid4().hex, estimated_tokens=seconds,
                policies=active_policies,
            )
            db.commit()
        except QuotaExceededError as exc:
            db.rollback()
            from datetime import datetime, timezone

            from app.services.cloud_stt import CloudSTTQuotaError
            delay = max(1, (exc.retry_at - datetime.now(timezone.utc)).total_seconds())
            raise CloudSTTQuotaError("Free speech allowance is paused", delay) from exc
        try:
            result = dispatch()
        finally:
            # A transport failure may still have consumed provider audio capacity.
            record_provider_usage(db, usage, prompt_tokens=seconds, completion_tokens=0,
                                  finish_reason="audio-seconds")
            db.commit()
        return result


def metered_call(
    settings: Settings, provider: str, model: str, messages: list[dict[str, str]],
    schema: dict | None, max_tokens: int, dispatch: Callable[[], LLMResult],
) -> LLMResult:
    engine = _quota_engine(settings)
    factory = create_session_factory(engine)
    estimate = max_tokens + (len(json.dumps(messages, ensure_ascii=False).encode()) + len(json.dumps(schema).encode()) + 2) // 3
    policies = [
        QuotaPolicy(60, min(settings.quota_requests_minute, 20) if provider == "openrouter" else settings.quota_requests_minute, settings.quota_tokens_minute),
        QuotaPolicy(86400, min(settings.quota_requests_day, 50) if provider == "openrouter" else settings.quota_requests_day, settings.quota_tokens_day),
    ]
    with factory() as db:
        try:
            usage = reserve_provider_request(db, provider=provider, model=model, task="chat",
                idempotency_key=uuid.uuid4().hex, estimated_tokens=estimate, policies=policies)
            db.commit()
        except QuotaExceededError as exc:
            db.rollback()
            raise LLMQuotaError(f"Free quota exhausted until {exc.retry_at.isoformat()}") from exc
        try:
            result = dispatch()
        except LLMQuotaError:
            release_provider_reservation(db, usage, request_was_sent=True)
            db.commit()
            raise
        except Exception:
            # Unknown transport failures may have consumed tokens: conservatively charge reservation.
            record_provider_usage(db, usage, prompt_tokens=estimate, completion_tokens=0, finish_reason="unconfirmed")
            db.commit()
            raise
        tokens = result.usage
        prompt = tokens.get("prompt_tokens", tokens.get("total_tokens", estimate))
        completion = tokens.get("completion_tokens", 0)
        record_provider_usage(db, usage, prompt_tokens=prompt, completion_tokens=completion, finish_reason=result.finish_reason)
        db.commit()
        return result
