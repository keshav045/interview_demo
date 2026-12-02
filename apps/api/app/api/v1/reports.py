"""Report JSON and PDF download router (Section 12)."""

from pathlib import Path
from typing import Union

from fastapi import APIRouter, Depends, Response
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import AppError
from app.db.models import EvaluationJob, Interview, Report, User
from app.deps import get_app_settings, get_current_user, get_db_session
from app.schemas.report import ReportPayload, ReportPendingResponse
from app.services.pdf_report import render_report_pdf
from app.services.report_builder import build_and_store_report, get_report_pdf_path

router = APIRouter(prefix="/interviews", tags=["reports"])


def _load_authorized_interview(
    db: Session, interview_id: str, user_id: str
) -> Interview:
    interview = db.get(Interview, interview_id)
    if interview is None:
        raise AppError(404, "INTERVIEW_NOT_FOUND", "Interview not found.")
    if interview.user_id != user_id:
        raise AppError(403, "FORBIDDEN", "You do not have access to this interview.")
    return interview


@router.get(
    "/{interview_id}/report",
    response_model=Union[ReportPayload, ReportPendingResponse],
    responses={
        200: {"model": ReportPayload},
        202: {"model": ReportPendingResponse},
    },
)
def get_interview_report(
    interview_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> ReportPayload | Response:
    """Return evaluation report JSON, or HTTP 202 while background scoring finishes."""
    interview = _load_authorized_interview(db, interview_id, current_user.id)
    existing = db.scalar(select(Report).where(Report.interview_id == interview_id))
    if existing is not None:
        return ReportPayload.model_validate(existing.report_json)

    if interview.status in ("planned", "active"):
        raise AppError(
            409,
            "INTERVIEW_NOT_FINISHED",
            "Finish or complete all interview questions before requesting the report.",
        )

    if interview.status == "failed":
        raise AppError(
            503,
            "LLM_UNAVAILABLE",
            "Evaluation failed because the configured LLM provider could not complete scoring.",
        )

    if interview.status == "scoring":
        pending = ReportPendingResponse(interview_id=interview.id, status="scoring")
        paused = db.scalar(select(EvaluationJob).where(
            EvaluationJob.interview_id == interview.id,
            EvaluationJob.status == "queued", EvaluationJob.last_error_code.is_not(None),
        ).order_by(EvaluationJob.available_at))
        if paused is not None:
            pending.message = f"Your answers are saved. Evaluation is paused and will retry after {paused.available_at.isoformat()} UTC. You can leave and return from History."
        return JSONResponse(status_code=202, content=pending.model_dump(mode="json"))

    payload, _ = build_and_store_report(db, interview_id=interview.id, settings=settings)
    return payload


@router.get(
    "/{interview_id}/report.pdf",
    responses={
        200: {"content": {"application/pdf": {"schema": {"type": "string", "format": "binary"}}}},
        202: {"model": ReportPendingResponse},
    },
)
def get_interview_report_pdf(
    interview_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> Response:
    """Download the multi-page PDF evaluation report, or HTTP 202 while scoring runs."""
    interview = _load_authorized_interview(db, interview_id, current_user.id)
    existing = db.scalar(select(Report).where(Report.interview_id == interview_id))
    if existing is not None:
        pdf_path = (
            Path(existing.pdf_path)
            if existing.pdf_path
            else get_report_pdf_path(settings, interview.id)
        )
        if not pdf_path.exists():
            payload = ReportPayload.model_validate(existing.report_json)
            render_report_pdf(payload, pdf_path)
            existing.pdf_path = str(pdf_path)
            db.commit()
        return FileResponse(
            path=pdf_path,
            media_type="application/pdf",
            filename=f"interviewx_report_{interview.id}.pdf",
        )

    if interview.status in ("planned", "active"):
        raise AppError(
            409,
            "INTERVIEW_NOT_FINISHED",
            "Finish or complete all interview questions before downloading the PDF report.",
        )

    if interview.status == "failed":
        raise AppError(
            503,
            "LLM_UNAVAILABLE",
            "Evaluation failed because the configured LLM provider could not complete scoring.",
        )

    if interview.status == "scoring":
        pending = ReportPendingResponse(interview_id=interview.id, status="scoring")
        return JSONResponse(status_code=202, content=pending.model_dump(mode="json"))

    _, pdf_path = build_and_store_report(db, interview_id=interview.id, settings=settings)
    return FileResponse(
        path=pdf_path,
        media_type="application/pdf",
        filename=f"interviewx_report_{interview.id}.pdf",
    )
