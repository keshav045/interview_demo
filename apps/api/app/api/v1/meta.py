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
    livekit_enabled: bool = False
    stt_provider: str = "local"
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
    stt_prov = settings.effective_stt_provider
    stt_summary = (
        "Audio answers are transcribed in-browser via SpeechRecognition; raw audio is not uploaded."
        if stt_prov == "browser"
        else (
            "Voice recordings are sent to Deepgram Nova-3 for transcription."
            if stt_prov == "deepgram"
            else (
                "Voice recordings are sent to Groq Whisper when cloud speech is used."
                if stt_prov == "groq"
                else "Voice recordings are transcribed locally and never sent off this host."
            )
        )
    )
    cloud_summary = (
        "Local-only mode active: resume text, answers, and transcripts stay on this host and are never sent to remote cloud LLMs."
        if is_local
        else f"Cloud processing ({provider}): redacted resume excerpts, questions, and submitted answers are sent to {provider}. {stt_summary} Direct email, phone, and URLs are redacted from resume text before cloud extraction."
    )
    tts_status = get_tts_mode(settings)
    resume_storage_note = (
        "Uploaded resume files are deleted immediately after parsing; extracted"
        if settings.ephemeral_storage
        else "Uploaded resume files,"
    )
    return PrivacyInfoResponse(
        privacy_mode=settings.privacy_mode,
        cloud_consent_required=not is_local,
        llm_provider=provider,
        retention_days=settings.retention_days,
        show_live_feedback=settings.show_live_feedback,
        tts_engine=settings.tts_engine,
        piper_available=tts_status["available"] == "true" and tts_status["engine"] == "piper",
        tts_notice=tts_status["message"],
        livekit_enabled=settings.livekit_enabled,
        stt_provider=stt_prov,
        max_upload_mb=settings.max_upload_mb,
        max_pdf_pages=settings.max_pdf_pages,
        stored_data_summary=(
            f"{resume_storage_note} parsed profile JSON, question/answer transcripts, rubric scores, "
            "and generated PDF reports are stored and auto-expired after "
            f"{settings.retention_days} days. Raw audio is deleted immediately after transcription unless opted in."
        ),
        cloud_transfer_summary=cloud_summary,
    )
