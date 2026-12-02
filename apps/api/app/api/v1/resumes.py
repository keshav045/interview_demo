"""Resume upload, profile review/edit, read, and delete endpoints."""

import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import AppError
from app.core.rate_limit import get_upload_limit, limiter
from app.core.timing import stage_timer
from app.db.models import AuditEvent, Interview, Resume, User
from app.deps import get_app_settings, get_current_user, get_db_session
from app.llm.base import LLMError
from app.llm.router import build_llm_router
from app.schemas.resume import ResumeDetailResponse, ResumeProfile
from app.services.resume_extractor import compute_parse_confidence, extract_resume_profile
from app.services.resume_parser import (
    clean_resume_text,
    extract_text_in_subprocess,
    validate_and_store_upload,
)

router = APIRouter(prefix="/resumes", tags=["resumes"])


def _build_detail_response(resume: Resume) -> ResumeDetailResponse:
    profile = ResumeProfile.model_validate(resume.profile_json)
    warning = (
        "Parse confidence is below 0.50; please review and fix extracted skills or experience before starting."
        if resume.parse_confidence < 0.5
        else None
    )
    return ResumeDetailResponse(
        resume_id=resume.id,
        filename=resume.filename,
        profile=profile,
        parse_confidence=resume.parse_confidence,
        low_confidence_warning=warning,
    )


@router.post("", response_model=ResumeDetailResponse, status_code=status.HTTP_201_CREATED)
@limiter.limit(get_upload_limit)
async def upload_resume(
    request: Request,
    file: UploadFile = File(...),
    cloud_consent: bool = Form(default=False),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> ResumeDetailResponse:
    """Upload PDF/DOCX resume, extract structured profile, and persist to DB."""
    del request
    if settings.privacy_mode == "cloud" and not cloud_consent:
        raise AppError(
            422,
            "CLOUD_CONSENT_REQUIRED",
            "Confirm cloud processing before uploading a resume in cloud mode.",
        )
    role = "fast" if settings.llm_mode == "online" else "interviewer"
    with stage_timer("upload", provider=settings.resolve_role_provider(role)):
        content = await file.read()
        filename = file.filename or "resume.pdf"
        stored_path, file_type = validate_and_store_upload(filename, content, settings=settings)

        try:
            pages, raw_text = extract_text_in_subprocess(stored_path, file_type)
            cleaned = clean_resume_text(raw_text, pages=pages)
            if len(cleaned.strip()) < 20:
                raise AppError(
                    422,
                    "UNREADABLE_RESUME",
                    "Could not extract enough text from this file (e.g., scanned PDF without OCR).",
                )
        except AppError:
            stored_path.unlink(missing_ok=True)
            raise

    router_llm = build_llm_router(settings, role=role)
    try:
        profile = await run_in_threadpool(extract_resume_profile, cleaned, router_llm, settings=settings)
    except LLMError:
        stored_path.unlink(missing_ok=True)
        raise
    persisted_file_path = str(stored_path)
    if settings.ephemeral_storage:
        stored_path.unlink(missing_ok=True)
        persisted_file_path = ""
    text_hash = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
    now = datetime.now(timezone.utc)

    resume = Resume(
        user_id=current_user.id,
        filename=Path(filename).name[:255],
        file_path=persisted_file_path,
        raw_text_hash=text_hash,
        cleaned_text=cleaned,
        profile_json=profile.model_dump(),
        parse_confidence=profile.parse_confidence,
        delete_after=now + timedelta(days=settings.retention_days),
        cloud_consent_at=now if cloud_consent else None,
        cloud_consent_provider=settings.resolve_role_provider(role) if cloud_consent else None,
    )
    db.add(resume)
    db.flush()
    db.add(
        AuditEvent(
            user_id=current_user.id,
            event="resume_uploaded",
            meta_json={
                "resume_id": resume.id,
                "file_type": file_type,
                "cloud_consent": cloud_consent,
                "llm_provider": settings.resolve_role_provider(role),
            },
        )
    )
    db.commit()
    db.refresh(resume)
    return _build_detail_response(resume)


@router.get("/{resume_id}", response_model=ResumeDetailResponse)
def get_resume(
    resume_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
) -> ResumeDetailResponse:
    """Fetch parsed resume profile owned by the authenticated user."""
    resume = db.get(Resume, resume_id)
    if resume is None:
        raise AppError(404, "RESUME_NOT_FOUND", "Resume not found.")
    if resume.user_id != current_user.id:
        raise AppError(403, "FORBIDDEN", "You do not have access to this resume.")
    return _build_detail_response(resume)


@router.put("/{resume_id}/profile", response_model=ResumeDetailResponse)
def update_resume_profile(
    resume_id: str,
    body: ResumeProfile,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
) -> ResumeDetailResponse:
    """Save candidate corrections to their parsed ResumeProfile."""
    resume = db.get(Resume, resume_id)
    if resume is None:
        raise AppError(404, "RESUME_NOT_FOUND", "Resume not found.")
    if resume.user_id != current_user.id:
        raise AppError(403, "FORBIDDEN", "You do not have access to this resume.")

    body.parse_confidence = max(
        body.parse_confidence, compute_parse_confidence(body, resume.cleaned_text)
    )
    resume.profile_json = body.model_dump()
    resume.parse_confidence = body.parse_confidence
    db.add(
        AuditEvent(
            user_id=current_user.id,
            event="resume_profile_updated",
            meta_json={"resume_id": resume.id},
        )
    )
    db.commit()
    db.refresh(resume)
    return _build_detail_response(resume)


@router.delete("/{resume_id}")
def delete_resume(
    resume_id: str,
    cascade: bool = Query(default=False),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
) -> dict[str, object]:
    """Delete resume file on disk and DB record, optionally cascading interviews."""
    resume = db.get(Resume, resume_id)
    if resume is None:
        raise AppError(404, "RESUME_NOT_FOUND", "Resume not found.")
    if resume.user_id != current_user.id:
        raise AppError(403, "FORBIDDEN", "You do not have access to this resume.")

    if resume.file_path:
        Path(resume.file_path).unlink(missing_ok=True)
    deleted_interviews = 0
    if cascade:
        linked = list(db.scalars(select(Interview).where(Interview.resume_id == resume.id)))
        for iv in linked:
            db.delete(iv)
            deleted_interviews += 1

    db.delete(resume)
    db.add(
        AuditEvent(
            user_id=current_user.id,
            event="resume_deleted",
            meta_json={"resume_id": resume_id, "cascade": cascade},
        )
    )
    db.commit()
    return {"deleted": True, "resume_id": resume_id, "deleted_interviews": deleted_interviews}
