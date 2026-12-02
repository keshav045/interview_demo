"""Single-consumer persisted evaluation worker, resumed at API startup."""

from threading import Event

from app.config import Settings
from app.core.logging import get_logger
from app.db.models import Interview
from app.db.session import create_db_engine, create_session_factory
from app.llm.base import LLMQuotaError
from app.services.quota_jobs import (
    claim_next_evaluation_job,
    complete_evaluation_job,
    fail_evaluation_job,
)

logger = get_logger("app.jobs")


def process_next_job(settings: Settings) -> bool:
    from app.api.v1.interviews import _run_background_post_answer

    factory = create_session_factory(create_db_engine(settings))
    with factory() as db:
        job = claim_next_evaluation_job(db, kinds=["evaluate"], lease_seconds=1800)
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
