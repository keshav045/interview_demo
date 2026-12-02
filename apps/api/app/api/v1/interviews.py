"""Interview creation, answer submission, history, and deletion endpoints."""

import inspect
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import AppError
from app.core.rate_limit import get_llm_limit, get_upload_limit, limiter
from app.core.timing import stage_timer
from app.db.models import Answer, AuditEvent, EvaluationJob, Interview, Report, Score, User
from app.db.session import create_db_engine, create_session_factory
from app.deps import get_app_settings, get_current_user, get_db_session
from app.llm.base import LLMError, PrivacyViolationError
from app.llm.router import build_llm_router
from app.schemas.audio import AudioTranscriptResponse
from app.schemas.interview import (
    AnswerSubmitRequest,
    AnswerSubmitResponse,
    InterviewCreateRequest,
    InterviewCreateResponse,
    InterviewFinishResponse,
    InterviewHistoryItem,
    InterviewHistoryResponse,
    InterviewStatusResponse,
)
from app.services.cloud_stt import (
    CloudSTTQuotaError,
    get_deepgram_stt_provider,
    get_groq_whisper_provider,
)
from app.services.interview_engine import (
    advance_online_interview_after_scoring,
    create_interview_session,
    finish_interview,
    get_interview_status,
    submit_answer,
)
from app.services.judge import judge_answer_full_detailed
from app.services.quota_jobs import enqueue_evaluation_job
from app.services.report_builder import build_and_store_report
from app.services.role_loader import load_role_profile
from app.services.stt import (
    compute_metrics_from_transcription,
    convert_to_16khz_mono_wav,
    transcribe_with_faster_whisper,
    validate_and_store_audio,
)
from app.services.tts import TTSUnavailableError, synthesize_question_audio

router = APIRouter(prefix="/interviews", tags=["interviews"])


@router.post("/{interview_id}/retry-evaluation")
def retry_evaluation(
    interview_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
) -> dict[str, object]:
    interview = db.get(Interview, interview_id)
    if interview is None:
        raise AppError(404, "INTERVIEW_NOT_FOUND", "Interview not found.")
    if interview.user_id != current_user.id:
        raise AppError(403, "FORBIDDEN", "You do not have access to this interview.")
    stale_cutoff = datetime.now(timezone.utc) - timedelta(seconds=60)
    jobs = list(
        db.scalars(
            select(EvaluationJob).where(
                EvaluationJob.interview_id == interview_id,
                (
                    (EvaluationJob.status == "failed")
                    | ((EvaluationJob.status == "running") & (EvaluationJob.locked_at <= stale_cutoff))
                ),
            )
        )
    )
    for job in jobs:
        job.status = "queued"
        job.attempts = 0
        job.locked_at = None
        job.available_at = datetime.now(timezone.utc)
        job.completed_at = None
        job.last_error_code = None
    if jobs:
        interview.status = "scoring" if interview.ended_at else "active"
    db.commit()
    return {"queued": len(jobs)}


def _run_background_post_answer(
    interview_id: str, settings: Settings, done: bool, question_id: str | None = None
) -> None:
    """Refine provisional scores with multi-run judge median and build report when done."""
    engine = create_db_engine(settings)
    factory = create_session_factory(engine)
    db = factory()
    try:
        interview = db.get(Interview, interview_id)
        if interview is None:
            return
        provider = build_llm_router(settings, role="judge")
        try:
            role_prof = load_role_profile(interview.role)
            comp_topics = {c.name: c.topics for c in role_prof.competencies}
        except AppError:
            comp_topics = {}

        target_questions = (
            [q for q in interview.questions if q.id == question_id]
            if question_id is not None
            else list(interview.questions)
        )
        for q in target_questions:
            if not q.answers:
                continue
            ans: Answer = q.answers[-1]
            if ans.score is not None and ans.score.run_count >= (1 if settings.llm_mode == "online" else settings.judge_runs):
                continue
            topics = comp_topics.get(q.competency, [q.competency])
            excerpt = f"Referenced item: {q.resume_ref}" if q.resume_ref else ""
            with stage_timer(
                "judge",
                interview_id=interview_id,
                question_idx=q.idx,
                provider=provider.provider_name,
                model=settings.resolve_role_model("judge"),
            ):
                eval_res = judge_answer_full_detailed(
                    question_text=q.text,
                    answer_text=ans.text,
                    expected_topics=topics,
                    resume_excerpt=excerpt,
                    provider=provider,
                    settings=settings,
                )
            if ans.score is None:
                db.add(
                    Score(
                        answer_id=ans.id,
                        clarity=eval_res.clarity,
                        depth=eval_res.depth,
                        relevance=eval_res.relevance,
                        correctness=eval_res.correctness,
                        concept_coverage=eval_res.concept_coverage,
                        practical_understanding=eval_res.practical_understanding,
                        confidence=None,
                        evidence_json=eval_res.evidence,
                        strengths=eval_res.strengths,
                        weaknesses=eval_res.weaknesses,
                        judge_provider=eval_res.judge_provider,
                        judge_model=eval_res.judge_model,
                        prompt_version=eval_res.prompt_version,
                        run_count=eval_res.run_count,
                        flags_json=eval_res.flags,
                    )
                )
            else:
                ans.score.clarity = eval_res.clarity
                ans.score.depth = eval_res.depth
                ans.score.relevance = eval_res.relevance
                ans.score.correctness = eval_res.correctness
                ans.score.concept_coverage = eval_res.concept_coverage
                ans.score.practical_understanding = eval_res.practical_understanding
                ans.score.evidence_json = eval_res.evidence
                ans.score.strengths = eval_res.strengths
                ans.score.weaknesses = eval_res.weaknesses
                ans.score.judge_provider = eval_res.judge_provider
                ans.score.judge_model = eval_res.judge_model
                ans.score.prompt_version = eval_res.prompt_version
                ans.score.run_count = eval_res.run_count
                ans.score.flags_json = eval_res.flags
            db.commit()

        if settings.llm_mode == "online" and not done and question_id is not None:
            db.expire_all()
            db.refresh(interview)
            scored_question = next(
                (question for question in interview.questions if question.id == question_id), None
            )
            if (
                scored_question is not None
                and scored_question.answers
                and scored_question.answers[-1].score is not None
            ):
                interviewer = build_llm_router(settings, role="interviewer")
                advance_online_interview_after_scoring(
                    db,
                    interview=interview,
                    question=scored_question,
                    interviewer_provider=interviewer,
                )
                db.commit()
        db.commit()

        if done:
            build_and_store_report(
                db,
                interview_id=interview_id,
                settings=settings,
                provider=provider,
            )
    except LLMError:
        db.rollback()
        if settings.llm_mode == "online":
            raise
        failed_iv = db.get(Interview, interview_id)
        if failed_iv is not None:
            failed_iv.status = "failed"
            db.commit()
    finally:
        db.close()
        engine.dispose()


@router.post("", response_model=InterviewCreateResponse, status_code=status.HTTP_201_CREATED)
@limiter.limit(get_llm_limit)
def create_interview(
    request: Request,
    body: InterviewCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> InterviewCreateResponse:
    """Create an interview session, plan tailored questions, and return the first question."""
    del request
    provider = build_llm_router(settings, role="interviewer")
    return create_interview_session(
        db,
        user_id=current_user.id,
        body=body,
        provider=provider,
        settings=settings,
    )


@router.post("/{interview_id}/answers", response_model=AnswerSubmitResponse)
@limiter.limit(get_llm_limit)
def post_answer(
    request: Request,
    interview_id: str,
    body: AnswerSubmitRequest,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> AnswerSubmitResponse:
    """Submit a candidate answer and receive next question, follow-up, or completion flag."""
    del request
    provider = build_llm_router(settings, role="judge")
    interviewer_provider = build_llm_router(settings, role="interviewer")
    resp = submit_answer(
        db,
        interview_id=interview_id,
        user_id=current_user.id,
        body=body,
        provider=provider,
        settings=settings,
        interviewer_provider=interviewer_provider,
    )
    if settings.llm_mode != "online":
        background_tasks.add_task(
            _run_background_post_answer, interview_id, settings, resp.done, body.question_id
        )
    return resp


@router.post("/{interview_id}/audio", response_model=AudioTranscriptResponse)
@limiter.limit(get_upload_limit)
async def upload_audio_answer(
    request: Request,
    interview_id: str,
    question_id: str = Form(...),
    keep_audio: bool = Form(default=False),
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> AudioTranscriptResponse:
    """Transcribe spoken answer, compute delivery metrics, and store pending metadata."""
    del request
    interview = db.get(Interview, interview_id)
    if interview is None:
        raise AppError(404, "INTERVIEW_NOT_FOUND", "Interview not found.")
    if interview.user_id != current_user.id:
        raise AppError(403, "FORBIDDEN", "You do not have access to this interview.")
    if interview.status != "active":
        raise AppError(409, "INTERVIEW_NOT_ACTIVE", "Interview is not active.")

    target_q = next((q for q in interview.questions if q.id == question_id), None)
    if target_q is None:
        raise AppError(404, "QUESTION_NOT_FOUND", "Question not found in this interview.")
    if target_q.answers or target_q.idx != int((interview.settings_json or {}).get("current_idx", 1)):
        raise AppError(409, "INVALID_QUESTION_STATE", "Record an answer for the current question.")

    if settings.effective_stt_provider == "browser":
        return AudioTranscriptResponse(
            question_id=question_id,
            transcript="",
            delivery_metrics=None,
            stt_engine="browser-speech",
            audio_retained=False,
            fallback_to_text=True,
            message="Server speech recognition is disabled in hosted mode; use browser dictation or type your answer.",
        )

    if settings.effective_stt_provider in {"groq", "deepgram"} and (
        interview.resume is None or interview.resume.cloud_consent_at is None
    ):
        raise AppError(422, "CLOUD_CONSENT_REQUIRED", "Upload your resume with cloud consent before using cloud speech.")

    with stage_timer("upload", interview_id=interview_id, question_idx=target_q.idx):
        raw_bytes = await file.read()
        stored_path = validate_and_store_audio(
            file.filename or "answer.webm",
            raw_bytes,
            keep_audio=keep_audio,
            settings=settings,
        )
    wav_path = stored_path.with_suffix(".16k.wav")
    retained_path: str | None = str(stored_path) if keep_audio else None

    try:
        with stage_timer("convert", interview_id=interview_id, question_idx=target_q.idx):
            duration_s = convert_to_16khz_mono_wav(stored_path, wav_path)
        with stage_timer(
            "stt",
            interview_id=interview_id,
            question_idx=target_q.idx,
            model=settings.stt_model,
        ):
            resume_skills: list[str] = []
            if interview.resume is not None and isinstance(interview.resume.profile_json, dict):
                raw_skills = interview.resume.profile_json.get("skills", [])
                if isinstance(raw_skills, list):
                    resume_skills = [str(s) for s in raw_skills]
            role_topics: list[str] = []
            try:
                rp = load_role_profile(interview.role)
                role_topics = [topic for comp in rp.competencies for topic in comp.topics]
            except AppError:
                role_topics = []

            if settings.effective_stt_provider == "deepgram":
                tx = get_deepgram_stt_provider(
                    settings.deepgram_api_key, timeout_s=settings.stt_timeout_s,
                ).transcribe(
                    wav_path,
                    duration_s,
                    model=settings.deepgram_stt_model,
                    resume_skills=resume_skills,
                    role_topics=role_topics,
                    language=settings.stt_language,
                    quota_settings=settings,
                )
            elif settings.effective_stt_provider == "groq":
                tx = get_groq_whisper_provider(
                    settings.groq_api_key, timeout_s=settings.stt_timeout_s,
                ).transcribe(
                    wav_path, duration_s, resume_skills=resume_skills,
                    role_topics=role_topics, language=settings.stt_language,
                    fast_model=settings.stt_fast_model, verify_model=settings.stt_verify_model,
                    verify_uncertain=settings.stt_verify_uncertain,
                    quota_settings=settings,
                )
            elif "resume_skills" in inspect.signature(transcribe_with_faster_whisper).parameters:
                tx = transcribe_with_faster_whisper(
                    wav_path,
                    duration_s,
                    settings=settings,
                    resume_skills=resume_skills,
                    role_topics=role_topics,
                )
            else:
                tx = transcribe_with_faster_whisper(wav_path, duration_s, settings=settings)
            metrics = compute_metrics_from_transcription(tx)
    except CloudSTTQuotaError as exc:
        stored_path.unlink(missing_ok=True)
        raise AppError(429, "SPEECH_QUOTA_EXHAUSTED", f"Speech quota paused. Retry in {int(exc.retry_after_s) + 1} seconds or type your answer.") from exc
    except AppError:
        stored_path.unlink(missing_ok=True)
        wav_path.unlink(missing_ok=True)
        raise
    except Exception:
        stored_path.unlink(missing_ok=True)
        wav_path.unlink(missing_ok=True)
        return AudioTranscriptResponse(
            question_id=question_id,
            transcript="",
            delivery_metrics=None,
            stt_engine="unavailable",
            audio_retained=False,
            fallback_to_text=True,
            message="Speech-to-text is unavailable; please type your answer instead.",
        )
    finally:
        wav_path.unlink(missing_ok=True)
        if not keep_audio:
            stored_path.unlink(missing_ok=True)

    meta = dict(interview.settings_json or {})
    pending = dict(meta.get("pending_audio") or {})
    pending[question_id] = {
        "delivery_json": metrics.model_dump(),
        "confidence_score": metrics.confidence_score,
        "audio_path": retained_path,
        "duration_s": metrics.duration_s,
        "raw_transcript": tx.raw_text or tx.text,
    }
    meta["pending_audio"] = pending
    interview.settings_json = meta
    db.add(
        AuditEvent(
            user_id=current_user.id,
            event="audio_transcribed",
            meta_json={
                "interview_id": interview_id,
                "question_id": question_id,
                "audio_retained": keep_audio,
            },
        )
    )
    db.commit()

    return AudioTranscriptResponse(
        question_id=question_id,
        transcript=tx.text,
        raw_transcript=tx.raw_text or tx.text,
        requires_confirmation=tx.requires_confirmation,
        verification_used=tx.verification_used,
        quality_flags=list(tx.quality_flags),
        delivery_metrics=metrics,
        stt_engine=tx.engine,
        language=tx.language,
        real_time_factor=tx.real_time_factor,
        audio_retained=keep_audio,
        fallback_to_text=False,
    )


@router.get(
    "/{interview_id}/questions/{question_id}/audio",
    responses={200: {"content": {"audio/wav": {}}}},
)
def get_question_audio(
    interview_id: str,
    question_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> FileResponse:
    """Synthesize and disk-cache question WAV audio via local Piper or report 503 fallback."""
    interview = db.get(Interview, interview_id)
    if interview is None:
        raise AppError(404, "INTERVIEW_NOT_FOUND", "Interview not found.")
    if interview.user_id != current_user.id:
        raise AppError(403, "FORBIDDEN", "You do not have access to this interview.")
    target_q = next((q for q in interview.questions if q.id == question_id), None)
    if target_q is None:
        raise AppError(404, "QUESTION_NOT_FOUND", "Question not found in this interview.")

    try:
        wav_path, cache_hit = synthesize_question_audio(target_q.text, settings=settings)
    except (TTSUnavailableError, PrivacyViolationError) as exc:
        raise AppError(503, "TTS_UNAVAILABLE", str(exc)) from exc

    return FileResponse(
        path=str(wav_path),
        media_type="audio/wav",
        filename=f"question_{target_q.idx}.wav",
        headers={
            "X-TTS-Cache": "hit" if cache_hit else "miss",
            "X-TTS-Engine": settings.tts_engine,
        },
    )


@router.post("/{interview_id}/finish", response_model=InterviewFinishResponse)
def finish_early(
    interview_id: str,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> InterviewFinishResponse:
    """End an interview early and mark it finished."""
    interview = finish_interview(db, interview_id=interview_id, user_id=current_user.id, commit=settings.llm_mode != "online")
    if settings.llm_mode == "online":
        enqueue_evaluation_job(db, kind="evaluate", idempotency_key=f"finish:{interview_id}",
                               interview_id=interview_id, payload={"done": True})
        db.commit()
    else:
        background_tasks.add_task(_run_background_post_answer, interview_id, settings, True)
    return InterviewFinishResponse(interview_id=interview.id, status=interview.status)


@router.get("/{interview_id}", response_model=InterviewStatusResponse)
def get_interview(
    interview_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
) -> InterviewStatusResponse:
    """Fetch persisted interview status, questions, and progress."""
    return get_interview_status(db, interview_id=interview_id, user_id=current_user.id)


@router.get("", response_model=InterviewHistoryResponse)
def list_interviews(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
) -> InterviewHistoryResponse:
    """List paginated interview history for the authenticated user."""
    total = int(
        db.scalar(
            select(func.count()).select_from(Interview).where(Interview.user_id == current_user.id)
        )
        or 0
    )
    rows = list(
        db.scalars(
            select(Interview)
            .where(Interview.user_id == current_user.id)
            .order_by(Interview.started_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
    )
    items: list[InterviewHistoryItem] = []
    for iv in rows:
        report = db.scalar(select(Report).where(Report.interview_id == iv.id))
        items.append(
            InterviewHistoryItem(
                interview_id=iv.id,
                role=iv.role,
                level=iv.level,
                mode=iv.mode,
                status=iv.status,
                overall_score=report.overall_score if report is not None else None,
                started_at=iv.started_at,
                ended_at=iv.ended_at,
            )
        )
    return InterviewHistoryResponse(items=items, total=total, page=page, page_size=page_size)


@router.delete("/{interview_id}")
def delete_interview(
    interview_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
) -> dict[str, object]:
    """Delete an interview and cascade-remove its questions, answers, scores, and report."""
    interview = db.get(Interview, interview_id)
    if interview is None:
        raise AppError(404, "INTERVIEW_NOT_FOUND", "Interview not found.")
    if interview.user_id != current_user.id:
        raise AppError(403, "FORBIDDEN", "You do not have access to this interview.")

    for q in interview.questions:
        for ans in q.answers:
            if ans.audio_path:
                Path(ans.audio_path).unlink(missing_ok=True)
    if interview.report and interview.report.pdf_path:
        Path(interview.report.pdf_path).unlink(missing_ok=True)

    db.delete(interview)
    db.add(
        AuditEvent(
            user_id=current_user.id,
            event="interview_deleted",
            meta_json={"interview_id": interview_id},
        )
    )
    db.commit()
    return {"deleted": True, "interview_id": interview_id}
