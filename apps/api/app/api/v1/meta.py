"""Read-only runtime metadata endpoints for role profiles and privacy disclosure."""

from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.config import Settings
from app.deps import get_app_settings
from app.services.role_loader import list_role_profiles
from app.services.tts import get_tts_mode

router = APIRouter(prefix="/meta", tags=["meta"])


class RoleOption(BaseModel):
    """Frontend selector option loaded from YAML role profile."""

    id: str
    title: str
    levels: list[str]
    required_skills: list[str]
    nice_to_have: list[str]


class RolesListResponse(BaseModel):
    """Available target interview roles."""

    roles: list[RoleOption]


class PrivacyInfoResponse(BaseModel):
    """Non-sensitive privacy, retention, and provider disclosure for Settings UI."""

    privacy_mode: Literal["local", "cloud"]
    cloud_consent_required: bool
    llm_provider: str
    retention_days: int
    show_live_feedback: bool
    tts_engine: str
    piper_available: bool
    tts_notice: str
    max_upload_mb: int
    max_pdf_pages: int
    stored_data_summary: str
    cloud_transfer_summary: str


@router.get("/roles", response_model=RolesListResponse)
def get_roles() -> RolesListResponse:
    """List available interview role profiles."""
    profiles = list_role_profiles()
    return RolesListResponse(
        roles=[
            RoleOption(
                id=p.id,
                title=p.title,
                levels=p.levels,
                required_skills=p.required_skills,
                nice_to_have=p.nice_to_have,
            )
            for p in profiles
        ]
    )


@router.get("/privacy", response_model=PrivacyInfoResponse)
def get_privacy_info(settings: Settings = Depends(get_app_settings)) -> PrivacyInfoResponse:
    """Return runtime data retention and LLM cloud disclosure settings."""
    provider = settings.resolve_role_provider()
    is_local = settings.privacy_mode == "local"
    cloud_summary = (
        "Local-only mode active: resume text, answers, and transcripts stay on this host and are never sent to remote cloud LLMs."
        if is_local
        else "Cloud processing: resume excerpts and interview answers are sent to the configured AI provider. Voice recordings are sent to Groq when cloud speech is enabled. Direct contact details are redacted from resume text before extraction."
    )
    tts_status = get_tts_mode(settings)
    return PrivacyInfoResponse(
        privacy_mode=settings.privacy_mode,
        cloud_consent_required=not is_local,
        llm_provider=provider,
        retention_days=settings.retention_days,
        show_live_feedback=settings.show_live_feedback,
        tts_engine=settings.tts_engine,
        piper_available=tts_status["available"] == "true" and tts_status["engine"] == "piper",
        tts_notice=tts_status["message"],
        max_upload_mb=settings.max_upload_mb,
        max_pdf_pages=settings.max_pdf_pages,
        stored_data_summary=(
            "Uploaded resume files, parsed profile JSON, question/answer transcripts, rubric scores, "
            "and generated PDF reports are stored locally and auto-expired after "
            f"{settings.retention_days} days. Raw audio is deleted immediately after transcription unless opted in."
        ),
        cloud_transfer_summary=cloud_summary,
    )
