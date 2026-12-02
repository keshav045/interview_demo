"""Durable free-tier quota accounting and resumable evaluation job tests."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import select

from app.config import Settings
from app.db.models import EvaluationJob, ProviderQuotaBucket
from app.db.session import create_session_factory, init_db
from app.services.quota_jobs import (
    DurableStateError,
    QuotaExceededError,
    QuotaPolicy,
    claim_next_evaluation_job,
    complete_evaluation_job,
    enqueue_evaluation_job,
    fail_evaluation_job,
    record_provider_usage,
    release_provider_reservation,
    reserve_provider_request,
)


@pytest.fixture
def quota_db(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'quota-jobs.db'}",
    )
    engine = init_db(settings)
    factory = create_session_factory(engine)
    session = factory()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def test_provider_quota_reservation_completion_release_and_idempotency(quota_db) -> None:
    now = datetime(2026, 12, 2, 2, 0, 10, tzinfo=timezone.utc)
    policies = [
        QuotaPolicy(window_seconds=60, request_limit=2, token_limit=1000),
        QuotaPolicy(window_seconds=86_400, request_limit=10, token_limit=5000),
    ]

    first = reserve_provider_request(
        quota_db,
        provider="groq",
        model="openai/gpt-oss-120b",
        task="judge",
        idempotency_key="answer-1-judge-v1",
        estimated_tokens=600,
        policies=policies,
        now=now,
    )
    quota_db.commit()
    duplicate = reserve_provider_request(
        quota_db,
        provider="groq",
        model="openai/gpt-oss-120b",
        task="judge",
        idempotency_key="answer-1-judge-v1",
        estimated_tokens=600,
        policies=policies,
        now=now,
    )
    assert duplicate.id == first.id

    with pytest.raises(QuotaExceededError) as exhausted:
        reserve_provider_request(
            quota_db,
            provider="groq",
            model="openai/gpt-oss-120b",
            task="judge",
            idempotency_key="answer-2-judge-v1",
            estimated_tokens=500,
            policies=policies,
            now=now,
        )
    assert exhausted.value.retry_at == datetime(2026, 12, 2, 2, 1, tzinfo=timezone.utc)
    buckets = list(quota_db.scalars(select(ProviderQuotaBucket)))
    assert all(bucket.request_count == 1 for bucket in buckets)
    assert all(bucket.reserved_tokens == 600 for bucket in buckets)

    completed = record_provider_usage(
        quota_db,
        first,
        prompt_tokens=350,
        completion_tokens=100,
        finish_reason="stop",
        now=now + timedelta(seconds=2),
    )
    quota_db.commit()
    assert completed.status == "completed"
    assert completed.total_tokens == 450
    assert record_provider_usage(
        quota_db,
        completed,
        prompt_tokens=350,
        completion_tokens=100,
        finish_reason="stop",
        now=now + timedelta(seconds=3),
    ).id == completed.id

    second = reserve_provider_request(
        quota_db,
        provider="groq",
        model="openai/gpt-oss-120b",
        task="judge",
        idempotency_key="answer-2-judge-v1",
        estimated_tokens=500,
        policies=policies,
        now=now + timedelta(seconds=4),
    )
    released = release_provider_reservation(
        quota_db,
        second,
        request_was_sent=False,
        now=now + timedelta(seconds=5),
    )
    quota_db.commit()
    assert released.status == "released"

    minute_bucket = quota_db.scalar(
        select(ProviderQuotaBucket).where(ProviderQuotaBucket.window_seconds == 60)
    )
    assert minute_bucket is not None
    assert minute_bucket.request_count == 1
    assert minute_bucket.reserved_tokens == 0
    assert minute_bucket.consumed_tokens == 450

    with pytest.raises(DurableStateError, match="different reservation"):
        reserve_provider_request(
            quota_db,
            provider="groq",
            model="openai/gpt-oss-20b",
            task="resume",
            idempotency_key="answer-1-judge-v1",
            estimated_tokens=600,
            policies=policies,
            now=now,
        )


def test_evaluation_job_retry_completion_and_lease_exhaustion(quota_db) -> None:
    now = datetime(2026, 12, 2, 3, 0, tzinfo=timezone.utc)
    job = enqueue_evaluation_job(
        quota_db,
        kind="score_answer",
        idempotency_key="score-answer-1-v1",
        payload={"answer_id": "answer-1"},
        max_attempts=3,
        now=now,
    )
    quota_db.commit()
    duplicate = enqueue_evaluation_job(
        quota_db,
        kind="score_answer",
        idempotency_key="score-answer-1-v1",
        payload={"answer_id": "answer-1"},
        max_attempts=3,
        now=now,
    )
    assert duplicate.id == job.id
    with pytest.raises(DurableStateError, match="different job"):
        enqueue_evaluation_job(
            quota_db,
            kind="build_report",
            idempotency_key="score-answer-1-v1",
            payload={"answer_id": "answer-1"},
            max_attempts=3,
            now=now,
        )

    claimed = claim_next_evaluation_job(quota_db, now=now)
    assert claimed is not None
    assert (claimed.status, claimed.attempts) == ("running", 1)
    retry = fail_evaluation_job(
        quota_db,
        claimed,
        error_code="LLM_UNAVAILABLE",
        error_message="Provider temporarily unavailable",
        retry_delay_seconds=60,
        now=now,
    )
    quota_db.commit()
    assert retry.status == "queued"
    assert claim_next_evaluation_job(quota_db, now=now + timedelta(seconds=30)) is None

    claimed_again = claim_next_evaluation_job(quota_db, now=now + timedelta(seconds=61))
    assert claimed_again is not None
    assert claimed_again.attempts == 2
    succeeded = complete_evaluation_job(
        quota_db,
        claimed_again,
        result={"score_id": "score-1"},
        now=now + timedelta(seconds=62),
    )
    quota_db.commit()
    assert succeeded.status == "succeeded"
    assert complete_evaluation_job(
        quota_db,
        succeeded,
        result={"score_id": "score-1"},
        now=now + timedelta(seconds=63),
    ).id == succeeded.id

    stale = enqueue_evaluation_job(
        quota_db,
        kind="build_report",
        idempotency_key="report-1-v1",
        payload={"interview_id": "interview-1"},
        max_attempts=2,
        now=now,
    )
    quota_db.commit()
    first_claim = claim_next_evaluation_job(
        quota_db, kinds=["build_report"], lease_seconds=10, now=now
    )
    assert first_claim is not None and first_claim.id == stale.id
    second_claim = claim_next_evaluation_job(
        quota_db,
        kinds=["build_report"],
        lease_seconds=10,
        now=now + timedelta(seconds=11),
    )
    assert second_claim is not None
    assert second_claim.attempts == 2
    assert (
        claim_next_evaluation_job(
            quota_db,
            kinds=["build_report"],
            lease_seconds=10,
            now=now + timedelta(seconds=22),
        )
        is None
    )
    quota_db.expire_all()
    exhausted = quota_db.get(EvaluationJob, stale.id)
    assert exhausted is not None
    assert exhausted.status == "failed"
    assert exhausted.last_error_code == "LEASE_EXHAUSTED"


def test_speech_meter_reserves_seconds_and_blocks_before_dispatch(tmp_path):
    from app.db.models import ProviderUsage
    from app.services.cloud_stt import CloudSTTQuotaError
    from app.services.provider_meter import metered_speech_call

    cfg = Settings(_env_file=None, storage_dir=str(tmp_path / "speech-storage"))
    calls = []

    def dispatch():
        calls.append(True)
        return {"text": "Synthetic speech"}

    assert metered_speech_call(cfg, "whisper-large-v3-turbo", 12.3, dispatch)["text"]
    meter_cfg = cfg.model_copy(update={"database_url": f"sqlite:///{(tmp_path / 'speech-storage/provider-quota.db').as_posix()}"})
    with create_session_factory(init_db(meter_cfg))() as db:
        usage = db.scalar(select(ProviderUsage))
        assert usage.status == "completed"
        assert usage.task == "transcription-audio-seconds"
        assert usage.total_tokens == 13
    with pytest.raises(CloudSTTQuotaError):
        metered_speech_call(cfg, "whisper-large-v3-turbo", 7201, dispatch)
    assert len(calls) == 1
