"""Operational endpoints such as token-protected scheduled retention purge."""

import hmac

from fastapi import APIRouter, Depends, Header
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import AppError
from app.deps import get_app_settings, get_db_session
from app.services.retention import purge_expired_data

router = APIRouter(prefix="/ops", tags=["ops"])


class RetentionRunResponse(BaseModel):
    """Summary counts returned by the scheduled retention purge endpoint."""

    deleted_resumes: int
    deleted_interviews: int
    deleted_files: int
    deleted_guests: int


@router.post("/retention", response_model=RetentionRunResponse)
def run_retention_cleanup(
    x_retention_token: str | None = Header(default=None, alias="X-Retention-Token"),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> RetentionRunResponse:
    """Purge expired uploads, interviews, and guest sessions when authenticated with cron token."""
    expected = settings.retention_cron_token.strip()
    if not expected:
        raise AppError(
            503,
            "RETENTION_NOT_CONFIGURED",
            "RETENTION_CRON_TOKEN must be configured before invoking remote retention cleanup.",
        )
    provided = (x_retention_token or "").strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise AppError(403, "FORBIDDEN", "Invalid retention cleanup token.")

    summary = purge_expired_data(db, retention_days=settings.retention_days)
    return RetentionRunResponse(**summary)
