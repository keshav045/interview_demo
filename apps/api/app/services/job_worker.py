"""Single-consumer persisted evaluation worker, resumed at API startup."""

from threading import Event

from sqlalchemy import exists, select, update

from app.config import Settings
from app.core.logging import get_logger
from app.db.models import EvaluationJob, Interview
from app.db.session import create_db_engine, create_session_factory
from app.llm.base import LLMQuotaError
from app.services.quota_jobs import (
    claim_next_evaluation_job,
    complete_evaluation_job,
    enqueue_evaluation_job,
    fail_evaluation_job,
    reclaim_stale_running_jobs,
)

logger = get_logger("app.jobs")


def recover_interrupted_jobs(settings: Settings, *, stale_after_seconds: int = 60) -> None:
    """Re-queue stale running jobs and rescue interviews stranded in 'scoring' after sleep/restart."""
    factory = create_session_factory(create_db_engine(settings))
    with factory() as db:
        requeued, exhausted = reclaim_stale_running_jobs(db, stale_after_seconds=stale_after_seconds)
        failed_ivs = 0
        resumed_ivs = 0
        scoring_ids = list(db.scalars(select(Interview.id).where(Interview.status == "scoring")))
        for iv_id in scoring_ids:
            has_pending = bool(
                db.scalar(
                    select(
                        exists().where(
                            EvaluationJob.interview_id == iv_id,
                            EvaluationJob.status.in_(["queued", "running"]),
                        )
                    )
                )
            )
            if has_pending:
                continue
            has_failed = bool(
                db.scalar(
                    select(
                        exists().where(
                            EvaluationJob.interview_id == iv_id,
                            EvaluationJob.status == "failed",
                        )
                    )
                )
            )
            if has_failed:
                db.execute(update(Interview).where(Interview.id == iv_id).values(status="failed"))
                failed_ivs += 1
            else:
                enqueue_evaluation_job(
                    db,
                    kind="evaluate",
                    idempotency_key=f"recover:{iv_id}",
                    interview_id=iv_id,
                    payload={"done": True},
                )
                resumed_ivs += 1
        db.commit()
        if requeued or exhausted or failed_ivs or resumed_ivs:
            logger.info(
                "recovered_evaluation_jobs",
                requeued=requeued,
                exhausted=exhausted,
                failed_interviews=failed_ivs,
                resumed_interviews=resumed_ivs,
            )


def process_next_job(settings: Settings) -> bool:
    from app.api.v1.interviews import _run_background_post_answer

    factory = create_session_factory(create_db_engine(settings))
    with factory() as db:
        job = claim_next_evaluation_job(
            db, kinds=["evaluate"], lease_seconds=max(30, int(settings.job_lease_seconds))
        )
        db.commit()
        if job is None:
            return False
        try:
            _run_background_post_answer(
                str(job.interview_id), settings, bool(job.payload_json.get("done")),
                job.payload_json.get("question_id"),
            )
        except Exception as exc:
            db.rollback()
            if isinstance(exc, LLMQuotaError):
                # Quota waiting does not consume the finite failure retry budget.
                job.attempts = max(0, job.attempts - 1)
                db.flush()
            fail_evaluation_job(
                db, job, error_code=type(exc).__name__,
                error_message="Evaluation paused; saved answers are retained.",
                retry_delay_seconds=300 if isinstance(exc, LLMQuotaError) else 60,
            )
            if job.status == "failed":
                interview = db.get(Interview, job.interview_id)
                if interview is not None:
                    interview.status = "failed"
            logger.warning("evaluation_job_paused", job_id=job.id, error_type=type(exc).__name__)
        else:
            complete_evaluation_job(db, job, result={"completed": True})
        db.commit()
    return True


def run_worker(settings: Settings, stop: Event) -> None:
    while not stop.is_set():
        try:
            worked = process_next_job(settings)
        except Exception as exc:
            logger.warning("worker_error", error_type=type(exc).__name__)
            worked = False
        stop.wait(0.2 if worked else 2.0)
