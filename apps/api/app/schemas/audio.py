"""Pydantic schemas for audio upload, transcription, and TTS endpoints."""

from typing import Optional

from pydantic import BaseModel

from app.schemas.scoring import DeliveryMetrics


class AudioTranscriptResponse(BaseModel):
    """Response returned by POST /api/v1/interviews/{id}/audio."""

    question_id: str
    transcript: str
    raw_transcript: str | None = None
    requires_confirmation: bool = False
    verification_used: bool = False
    quality_flags: list[str] = []
    delivery_metrics: Optional[DeliveryMetrics] = None
    stt_engine: str
    language: Optional[str] = None
    real_time_factor: Optional[float] = None
    audio_retained: bool = False
    fallback_to_text: bool = False
    message: Optional[str] = None
