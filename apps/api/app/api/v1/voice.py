"""Owner-scoped LiveKit microphone sessions."""

import asyncio

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import AppError
from app.db.models import Interview, User
from app.deps import get_app_settings, get_current_user, get_db_session

router = APIRouter(prefix="/interviews", tags=["voice"])
sessions: dict[str, asyncio.Task] = {}


class VoiceConnection(BaseModel):
    url: str
    token: str
    question_id: str
    worker_identity: str


@router.post("/{interview_id}/voice", response_model=VoiceConnection)
async def connect_voice(
    request: Request, interview_id: str,
    user: User = Depends(get_current_user), db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> VoiceConnection:
    if not settings.livekit_enabled or not settings.livekit_api_secret:
        raise AppError(503, "VOICE_DISABLED", "Real-time voice is not configured. Use recorded voice.")
    interview = db.get(Interview, interview_id)
    if interview is None:
        raise AppError(404, "INTERVIEW_NOT_FOUND", "Interview not found.")
    if interview.user_id != user.id:
        raise AppError(403, "FORBIDDEN", "You do not have access to this interview.")
    if interview.status != "active":
        raise AppError(409, "INTERVIEW_NOT_ACTIVE", "Interview is not active.")
    question = next((q for q in interview.questions if q.idx == int(
        (interview.settings_json or {}).get("current_idx", 1)) and not q.answers), None)
    if question is None:
        raise AppError(409, "QUESTION_NOT_READY", "Wait for the next question.")
    if settings.privacy_mode == "cloud" and (
        interview.resume is None or interview.resume.cloud_consent_at is None
    ):
        raise AppError(422, "CLOUD_CONSENT_REQUIRED", "Confirm cloud consent before connecting voice.")
    from app.services.realtime_voice import bridge_utterance, room_token
    previous = sessions.pop(interview_id, None)
    if previous:
        previous.cancel()
        await asyncio.gather(previous, return_exceptions=True)
    ready = asyncio.get_running_loop().create_future()
    identity = f"candidate-{user.id}"
    task = asyncio.create_task(bridge_utterance(
        settings, interview_id, question.id, identity, request.headers.get("Authorization", ""), ready,
    ))
    sessions[interview_id] = task
    def finished(completed):
        if sessions.get(interview_id) is completed:
            sessions.pop(interview_id, None)
        if not completed.cancelled():
            completed.exception()
    task.add_done_callback(finished)
    try:
        await asyncio.wait_for(ready, timeout=12)
    except Exception as exc:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        raise AppError(503, "VOICE_UNAVAILABLE", "LiveKit is unavailable. Use recorded voice or text.") from exc
    return VoiceConnection(
        url=settings.livekit_url, token=room_token(settings, f"ix-{interview_id}", identity),
        question_id=question.id, worker_identity=f"bridge-{question.id}",
    )
