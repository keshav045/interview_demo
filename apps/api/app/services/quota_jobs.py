"""Persistent provider quota reservations and lease-based evaluation jobs."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import and_, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import EvaluationJob, ProviderQuotaBucket, ProviderUsage


class QuotaExceededError(RuntimeError):
    """Raised before dispatch when a configured request or token window is full."""

    def __init__(self, retry_at: datetime) -> None:
        self.retry_at = retry_at
        super().__init__(f"Provider quota exhausted until {retry_at.isoformat()}")


class DurableStateError(RuntimeError):
    """Raised when an idempotency key or state transition conflicts with stored state."""


@dataclass(frozen=True)
class QuotaPolicy:
    """Request and token ceilings for a fixed-duration provider window."""

    window_seconds: int
    request_limit: int
    token_limit: int

    def validate(self) -> None:
        if self.window_seconds <= 0 or self.request_limit <= 0 or self.token_limit <= 0:
            raise ValueError("Quota policy limits and window_seconds must be positive")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _affected_rows(result: Any) -> int:
    return int(getattr(result, "rowcount", 0) or 0)


def _ensure_utc(value: datetime) -> datetime:
    return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _window_bounds(now: datetime, window_seconds: int) -> tuple[datetime, datetime]:
    epoch = int(_ensure_utc(now).timestamp())
    start_epoch = epoch - (epoch % window_seconds)
    start = datetime.fromtimestamp(start_epoch, timezone.utc)
    return start, start + timedelta(seconds=window_seconds)


def _get_or_create_bucket(
    db: Session,
    *,
    provider: str,
    model: str,
    window_start: datetime,
    window_seconds: int,
    now: datetime,
) -> ProviderQuotaBucket:
    where = (
        ProviderQuotaBucket.provider == provider,
        ProviderQuotaBucket.model == model,
        ProviderQuotaBucket.window_start == window_start,
        ProviderQuotaBucket.window_seconds == window_seconds,
    )
    existing = db.scalar(select(ProviderQuotaBucket).where(*where))
    if existing is not None:
        return existing

    bucket = ProviderQuotaBucket(
        provider=provider,
        model=model,
        window_start=window_start,
        window_seconds=window_seconds,
        created_at=now,
        updated_at=now,
    )
    try:
        with db.begin_nested():
            db.add(bucket)
            db.flush()
        return bucket
    except IntegrityError:
        concurrent = db.scalar(select(ProviderQuotaBucket).where(*where))
        if concurrent is None:
            raise
        return concurrent


def reserve_provider_request(
    db: Session,
    *,
    provider: str,
    model: str,
    task: str,
    idempotency_key: str,
    estimated_tokens: int,
    policies: list[QuotaPolicy],
    now: datetime | None = None,
) -> ProviderUsage:
    """Atomically reserve every configured quota window before a provider call."""
    provider = provider.strip().lower()
    model = model.strip()
    task = task.strip().lower()
    key = idempotency_key.strip()
    if not provider or not model or not task or not key:
        raise ValueError("provider, model, task, and idempotency_key are required")
    if estimated_tokens <= 0:
        raise ValueError("estimated_tokens must be positive")
    if not policies:
        raise ValueError("At least one quota policy is required")
    for policy in policies:
        policy.validate()

    existing = db.scalar(select(ProviderUsage).where(ProviderUsage.idempotency_key == key))
    if existing is not None:
        expected = (provider, model, task, estimated_tokens)
        actual = (
            existing.provider,
            existing.model,
            existing.task,
            existing.reserved_tokens,
        )
        if actual != expected:
            raise DurableStateError("Idempotency key is already used by a different reservation")
        return existing

    effective_now = _ensure_utc(now or _utc_now())
    bucket_ids: list[str] = []
    reset_times: list[datetime] = []
    with db.begin_nested():
        for policy in policies:
            window_start, reset_at = _window_bounds(
                effective_now, policy.window_seconds
            )
            bucket = _get_or_create_bucket(
                db,
                provider=provider,
                model=model,
                window_start=window_start,
                window_seconds=policy.window_seconds,
                now=effective_now,
            )
            result = db.execute(
                update(ProviderQuotaBucket)
                .where(
                    ProviderQuotaBucket.id == bucket.id,
                    ProviderQuotaBucket.request_count < policy.request_limit,
                    (
                        ProviderQuotaBucket.consumed_tokens
                        + ProviderQuotaBucket.reserved_tokens
                        + estimated_tokens
                    )
                    <= policy.token_limit,
                )
                .values(
                    request_count=ProviderQuotaBucket.request_count + 1,
                    reserved_tokens=ProviderQuotaBucket.reserved_tokens + estimated_tokens,
                    updated_at=effective_now,
                )
            )
            if _affected_rows(result) != 1:
                raise QuotaExceededError(reset_at)
            bucket_ids.append(bucket.id)
            reset_times.append(reset_at)

        usage = ProviderUsage(
            idempotency_key=key,
            provider=provider,
            model=model,
            task=task,
            status="reserved",
            reserved_tokens=estimated_tokens,
            bucket_ids_json=bucket_ids,
            requested_at=effective_now,
            reset_at=min(reset_times),
        )
        db.add(usage)
        db.flush()
    return usage


def record_provider_usage(
    db: Session,
    usage: ProviderUsage,
    *,
    prompt_tokens: int,
    completion_tokens: int,
    finish_reason: str | None = None,
    now: datetime | None = None,
) -> ProviderUsage:
    """Finalize one reservation and transfer reserved tokens to actual consumption."""
    if prompt_tokens < 0 or completion_tokens < 0:
        raise ValueError("Provider token counts cannot be negative")
    total_tokens = prompt_tokens + completion_tokens
    effective_now = _ensure_utc(now or _utc_now())

    if usage.status == "completed":
        actual = (usage.prompt_tokens, usage.completion_tokens, usage.finish_reason)
        expected = (prompt_tokens, completion_tokens, finish_reason)
        if actual != expected:
            raise DurableStateError("Completed reservation cannot be recorded with different usage")
        return usage
    if usage.status != "reserved":
        raise DurableStateError(f"Cannot record provider usage from status '{usage.status}'")

    with db.begin_nested():
        transition = db.execute(
            update(ProviderUsage)
            .where(ProviderUsage.id == usage.id, ProviderUsage.status == "reserved")
            .values(
                status="completed",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                finish_reason=finish_reason,
                completed_at=effective_now,
            )
        )
        if _affected_rows(transition) != 1:
            db.refresh(usage)
            return record_provider_usage(
                db,
                usage,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                finish_reason=finish_reason,
                now=effective_now,
            )
        for bucket_id in usage.bucket_ids_json:
            db.execute(
                update(ProviderQuotaBucket)
                .where(ProviderQuotaBucket.id == bucket_id)
                .values(
                    reserved_tokens=ProviderQuotaBucket.reserved_tokens
                    - usage.reserved_tokens,
                    consumed_tokens=ProviderQuotaBucket.consumed_tokens + total_tokens,
                    updated_at=effective_now,
                )
            )
    db.expire(usage)
    db.refresh(usage)
    return usage


def release_provider_reservation(
    db: Session,
    usage: ProviderUsage,
    *,
    request_was_sent: bool,
    now: datetime | None = None,
) -> ProviderUsage:
    """Release unused token capacity after a call is cancelled or fails before completion."""
    if usage.status == "released":
        return usage
    if usage.status != "reserved":
        raise DurableStateError(f"Cannot release provider usage from status '{usage.status}'")
    effective_now = _ensure_utc(now or _utc_now())
    with db.begin_nested():
        transition = db.execute(
            update(ProviderUsage)
            .where(ProviderUsage.id == usage.id, ProviderUsage.status == "reserved")
            .values(status="released", completed_at=effective_now)
        )
        if _affected_rows(transition) != 1:
            db.refresh(usage)
            return release_provider_reservation(
                db, usage, request_was_sent=request_was_sent, now=effective_now
            )
        for bucket_id in usage.bucket_ids_json:
            values: dict[str, Any] = {
                "reserved_tokens": ProviderQuotaBucket.reserved_tokens
                - usage.reserved_tokens,
                "updated_at": effective_now,
            }
            if not request_was_sent:
                values["request_count"] = ProviderQuotaBucket.request_count - 1
            db.execute(
                update(ProviderQuotaBucket)
                .where(ProviderQuotaBucket.id == bucket_id)
                .values(**values)
            )
    db.expire(usage)
    db.refresh(usage)
    return usage


def enqueue_evaluation_job(
    db: Session,
    *,
    kind: str,
    idempotency_key: str,
    payload: dict[str, Any],
    interview_id: str | None = None,
    max_attempts: int = 3,
    available_at: datetime | None = None,
    now: datetime | None = None,
) -> EvaluationJob:
    """Persist a queued job, returning the existing row on an identical retry."""
    clean_kind = kind.strip().lower()
    key = idempotency_key.strip()
    if not clean_kind or not key:
        raise ValueError("kind and idempotency_key are required")
    if max_attempts <= 0:
        raise ValueError("max_attempts must be positive")

    existing = db.scalar(select(EvaluationJob).where(EvaluationJob.idempotency_key == key))
    if existing is not None:
        if (
            existing.kind != clean_kind
            or existing.interview_id != interview_id
            or existing.payload_json != payload
            or existing.max_attempts != max_attempts
        ):
            raise DurableStateError("Idempotency key is already used by a different job")
        return existing

    effective_now = _ensure_utc(now or _utc_now())
    job = EvaluationJob(
        interview_id=interview_id,
        kind=clean_kind,
        status="queued",
        idempotency_key=key,
        payload_json=payload,
        max_attempts=max_attempts,
        available_at=_ensure_utc(available_at or effective_now),
        created_at=effective_now,
        updated_at=effective_now,
    )
    db.add(job)
    try:
        db.flush()
    except IntegrityError as exc:
        raise DurableStateError("Job idempotency key was claimed concurrently") from exc
    return job


def claim_next_evaluation_job(
    db: Session,
    *,
    kinds: list[str] | None = None,
    lease_seconds: int = 300,
    now: datetime | None = None,
) -> EvaluationJob | None:
    """Atomically claim due queued work or reclaim an expired running lease."""
    if lease_seconds <= 0:
        raise ValueError("lease_seconds must be positive")
    effective_now = _ensure_utc(now or _utc_now())
    lease_before = effective_now - timedelta(seconds=lease_seconds)

    db.execute(
        update(EvaluationJob)
        .execution_options(synchronize_session=False)
        .where(
            EvaluationJob.status == "running",
            EvaluationJob.locked_at <= lease_before,
            EvaluationJob.attempts >= EvaluationJob.max_attempts,
        )
        .values(
            status="failed",
            completed_at=effective_now,
            updated_at=effective_now,
            last_error_code="LEASE_EXHAUSTED",
            last_error_message="Worker lease expired after the maximum attempt count.",
        )
    )

    eligibility = or_(
        and_(
            EvaluationJob.status == "queued",
            EvaluationJob.available_at <= effective_now,
            EvaluationJob.attempts < EvaluationJob.max_attempts,
        ),
        and_(
            EvaluationJob.status == "running",
            EvaluationJob.locked_at <= lease_before,
            EvaluationJob.attempts < EvaluationJob.max_attempts,
        ),
    )
    query = select(EvaluationJob.id).where(eligibility)
    if kinds:
        clean_kinds = [kind.strip().lower() for kind in kinds if kind.strip()]
        if not clean_kinds:
            return None
        query = query.where(EvaluationJob.kind.in_(clean_kinds))
    candidate_ids = list(
        db.scalars(query.order_by(EvaluationJob.available_at, EvaluationJob.created_at).limit(20))
    )

    for job_id in candidate_ids:
        claimed = db.execute(
            update(EvaluationJob)
            .execution_options(synchronize_session=False)
            .where(EvaluationJob.id == job_id, eligibility)
            .values(
                status="running",
                attempts=EvaluationJob.attempts + 1,
                locked_at=effective_now,
                updated_at=effective_now,
            )
        )
        if _affected_rows(claimed) == 1:
            db.flush()
            return db.get(EvaluationJob, job_id, populate_existing=True)
    return None


def complete_evaluation_job(
    db: Session,
    job: EvaluationJob,
    *,
    result: dict[str, Any],
    now: datetime | None = None,
) -> EvaluationJob:
    """Transition a running job to succeeded, idempotently preserving its result."""
    if job.status == "succeeded":
        if job.result_json != result:
            raise DurableStateError("Succeeded job cannot be completed with a different result")
        return job
    if job.status != "running":
        raise DurableStateError(f"Cannot complete job from status '{job.status}'")
    effective_now = _ensure_utc(now or _utc_now())
    changed = db.execute(
        update(EvaluationJob)
        .where(EvaluationJob.id == job.id, EvaluationJob.status == "running")
        .values(
            status="succeeded",
            result_json=result,
            completed_at=effective_now,
            locked_at=None,
            updated_at=effective_now,
        )
    )
    if _affected_rows(changed) != 1:
        db.refresh(job)
        return complete_evaluation_job(db, job, result=result, now=effective_now)
    db.expire(job)
    db.refresh(job)
    return job


def fail_evaluation_job(
    db: Session,
    job: EvaluationJob,
    *,
    error_code: str,
    error_message: str,
    retry_delay_seconds: int = 0,
    now: datetime | None = None,
) -> EvaluationJob:
    """Schedule a bounded retry or permanently fail a running job."""
    if retry_delay_seconds < 0:
        raise ValueError("retry_delay_seconds cannot be negative")
    if job.status in {"queued", "failed"} and job.last_error_code == error_code:
        return job
    if job.status != "running":
        raise DurableStateError(f"Cannot fail job from status '{job.status}'")

    effective_now = _ensure_utc(now or _utc_now())
    terminal = job.attempts >= job.max_attempts
    values: dict[str, Any] = {
        "status": "failed" if terminal else "queued",
        "available_at": effective_now + timedelta(seconds=retry_delay_seconds),
        "locked_at": None,
        "last_error_code": error_code.strip()[:64] or "JOB_FAILED",
        "last_error_message": error_message.strip()[:1000],
        "updated_at": effective_now,
        "completed_at": effective_now if terminal else None,
    }
    changed = db.execute(
        update(EvaluationJob)
        .where(EvaluationJob.id == job.id, EvaluationJob.status == "running")
        .values(**values)
    )
    if _affected_rows(changed) != 1:
        db.refresh(job)
        return fail_evaluation_job(
            db,
            job,
            error_code=error_code,
            error_message=error_message,
            retry_delay_seconds=retry_delay_seconds,
            now=effective_now,
        )
    db.expire(job)
    db.refresh(job)
    return job


def reclaim_stale_running_jobs(
    db: Session,
    *,
    stale_after_seconds: int = 60,
    now: datetime | None = None,
) -> tuple[int, int]:
    """Recover jobs interrupted mid-run by container sleep/restart; return (requeued, failed)."""
    if stale_after_seconds < 0:
        raise ValueError("stale_after_seconds cannot be negative")
    effective_now = _ensure_utc(now or _utc_now())
    cutoff = effective_now - timedelta(seconds=stale_after_seconds)

    exhausted_res = db.execute(
        update(EvaluationJob)
        .execution_options(synchronize_session=False)
        .where(
            EvaluationJob.status == "running",
            EvaluationJob.locked_at <= cutoff,
            EvaluationJob.attempts >= EvaluationJob.max_attempts,
        )
        .values(
            status="failed",
            locked_at=None,
            completed_at=effective_now,
            updated_at=effective_now,
            last_error_code="WORKER_RESTARTED",
            last_error_message="Evaluation worker restarted after exceeding maximum attempts.",
        )
    )
    requeued_res = db.execute(
        update(EvaluationJob)
        .execution_options(synchronize_session=False)
        .where(
            EvaluationJob.status == "running",
            EvaluationJob.locked_at <= cutoff,
            EvaluationJob.attempts < EvaluationJob.max_attempts,
        )
        .values(
            status="queued",
            locked_at=None,
            available_at=effective_now,
            updated_at=effective_now,
            last_error_code="WORKER_RESTARTED",
            last_error_message="Resuming evaluation after service restart.",
        )
    )
    db.flush()
    return _affected_rows(requeued_res), _affected_rows(exhausted_res)
