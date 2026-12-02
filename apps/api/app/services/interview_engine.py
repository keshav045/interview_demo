"""Persistent database-backed interview state machine and orchestration."""

import statistics
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.core.errors import AppError
from app.core.timing import stage_timer
from app.db.models import (
    Answer,
    AuditEvent,
    EvaluationJob,
    Interview,
    Question,
    Resume,
    Score,
    User,
)
from app.llm.base import LLMError, LLMProvider, LLMUnavailableError
from app.prompts import load_prompt
from app.schemas.interview import (
    AnswerSubmitRequest,
    AnswerSubmitResponse,
    InterviewCreateRequest,
    InterviewCreateResponse,
    InterviewProgress,
    InterviewStatusResponse,
    LiveFeedback,
    QuestionOut,
)
from app.schemas.resume import ResumeProfile
from app.services.question_planner import plan_interview_questions, token_jaccard
from app.services.quota_jobs import enqueue_evaluation_job
from app.services.role_loader import load_role_profile

_MAX_INTERVIEW_SECONDS = 45 * 60
_DIFF_UP = {"easy": "medium", "medium": "hard", "hard": "hard"}
_DIFF_DOWN = {"hard": "medium", "medium": "easy", "easy": "easy"}


def _to_question_out(q: Question) -> QuestionOut:
    return QuestionOut(
        id=q.id,
        idx=q.idx,
        type=q.type,
        text=q.text,
        competency=q.competency,
        difficulty=q.difficulty,
        resume_ref=q.resume_ref,
    )


def _ensure_utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def create_interview_session(
    db: Session,
    *,
    user_id: str,
    body: InterviewCreateRequest,
    provider: LLMProvider,
    settings: Settings | None = None,
    request_id: str = "-",
) -> InterviewCreateResponse:
    """Validate resume ownership, guest caps, plan questions, and persist active interview state."""
    cfg = settings or get_settings()
    user = db.get(User, user_id)
    if user is not None and user.is_guest:
        cutoff_24h = datetime.now(timezone.utc) - timedelta(hours=24)
        recent_count = int(
            db.scalar(
                select(func.count())
                .select_from(Interview)
                .where(Interview.user_id == user_id, Interview.started_at >= cutoff_24h)
            )
            or 0
        )
        if recent_count >= cfg.guest_daily_interview_cap:
            raise AppError(
                429,
                "GUEST_DAILY_LIMIT",
                f"Guest sessions are limited to {cfg.guest_daily_interview_cap} interviews per 24 hours.",
            )

    resume = db.get(Resume, body.resume_id)
    if resume is None:
        raise AppError(404, "RESUME_NOT_FOUND", "Resume not found.")
    if resume.user_id != user_id:
        raise AppError(403, "FORBIDDEN", "You do not have access to this resume.")
    if cfg.privacy_mode == "cloud" and resume.cloud_consent_at is None:
        raise AppError(422, "CLOUD_CONSENT_REQUIRED", "Re-upload this resume with cloud processing consent.")

    role_profile = load_role_profile(body.role)
    profile = ResumeProfile.model_validate(resume.profile_json)
    planned_items = plan_interview_questions(
        profile=profile,
        role_profile=role_profile,
        level=body.level,
        num_questions=body.num_questions,
        provider=provider,
        jd_text=body.jd_text,
        request_id=request_id,
    )

    interviewer_prov = str(
        getattr(provider, "last_provider", getattr(provider, "provider_name", "unknown"))
    )
    interviewer_model = str(
        getattr(provider, "last_model", getattr(provider, "model", getattr(provider, "model_name", "unknown")))
    )

    interview = Interview(
        user_id=user_id,
        resume_id=resume.id,
        role=body.role,
        level=body.level,
        jd_text=body.jd_text,
        mode=body.mode,
        status="active",
        settings_json={
            "num_questions": len(planned_items),
            "current_idx": 1,
            "total_followups": 0,
            "interviewer_provider": interviewer_prov,
            "interviewer_model": interviewer_model,
            "used_mock_interviewer": interviewer_prov == "mock",
        },
    )
    db.add(interview)
    db.flush()

    q_rows: list[Question] = []
    for idx, item in enumerate(planned_items, start=1):
        row = Question(
            interview_id=interview.id,
            idx=idx,
            text=item.text,
            type=item.type,
            resume_ref=item.resume_ref,
            competency=item.competency,
            difficulty=item.difficulty,
            parent_question_id=None,
        )
        db.add(row)
        q_rows.append(row)

    db.flush()
    db.add(
        AuditEvent(
            user_id=user_id,
            event="interview_created",
            meta_json={"interview_id": interview.id, "role": body.role, "level": body.level},
        )
    )
    db.commit()

    first_q = q_rows[0]
    return InterviewCreateResponse(
        interview_id=interview.id,
        status=interview.status,
        progress=InterviewProgress(asked=1, total=len(q_rows)),
        question=_to_question_out(first_q),
    )


def _generate_followup_text(
    question: Question,
    answer_text: str,
    weaknesses: list[str],
    provider: LLMProvider,
) -> str:
    _, sys_text, user_tpl = load_prompt("followup")
    user_content = user_tpl.format(
        question=question.text,
        answer=answer_text[:1000],
        weaknesses="; ".join(weaknesses) or "Needs deeper technical specifics",
    )
    try:
        res = provider.generate(
            [
                {"role": "system", "content": sys_text},
                {"role": "user", "content": user_content},
            ],
            temperature=0.2,
            max_tokens=100,
        )
        text = " ".join(res.text.strip().split())
        words = text.split()
        if len(words) > 25:
            text = " ".join(words[:25]) + "?"
        if text and token_jaccard(text, question.text) < 0.6:
            return text
    except LLMUnavailableError:
        raise
    except LLMError:
        pass
    return "Could you walk through a concrete example, trade-off, or failure case for that?"


def _fast_provisional_judge(
    question: Question,
    answer_text: str,
    resume_excerpt: str,
    expected_topics: list[str],
    provider: LLMProvider,
    request_id: str = "-",
) -> tuple[int, int, int, dict[str, str], list[str], list[str], str, str, str, list[str]]:
    """Run fast single-pass scoring for follow-up decisions with provider provenance."""
    from app.services.judge import judge_answer_single_detailed

    res = judge_answer_single_detailed(
        question_text=question.text,
        answer_text=answer_text,
        expected_topics=expected_topics,
        resume_excerpt=resume_excerpt,
        provider=provider,
        request_id=request_id,
    )
    return (
        res.clarity,
        res.depth,
        res.relevance,
        res.evidence,
        res.strengths,
        res.weaknesses,
        res.judge_provider,
        res.judge_model,
        res.prompt_version,
        res.flags,
    )


def _score_answer_provisional(
    question: Question,
    answer_text: str,
    resume_excerpt: str,
    expected_topics: list[str],
    provider: LLMProvider,
    request_id: str,
) -> tuple[int, int, int, dict[str, str], list[str], list[str], str, str, str, list[str]]:
    return _fast_provisional_judge(
        question, answer_text, resume_excerpt, expected_topics, provider, request_id
    )


def _adapt_upcoming_difficulty(questions: list[Question], current_idx: int) -> None:
    """Adjust next technical question difficulty based on last two non-followup depths."""
    scored_depths: list[int] = []
    for q in sorted(questions, key=lambda item: item.idx):
        if q.type == "followup" or not q.answers:
            continue
        ans = q.answers[-1]
        if ans.score is not None:
            scored_depths.append(ans.score.depth)

    if len(scored_depths) < 2:
        return

    last_two = scored_depths[-2:]
    next_tech = next(
        (
            q
            for q in sorted(questions, key=lambda item: item.idx)
            if q.idx > current_idx and q.type == "technical" and not q.answers
        ),
        None,
    )
    if next_tech is None:
        return

    if all(d >= 4 for d in last_two):
        next_tech.difficulty = _DIFF_UP.get(next_tech.difficulty, next_tech.difficulty)
    elif all(d <= 2 for d in last_two):
        next_tech.difficulty = _DIFF_DOWN.get(next_tech.difficulty, next_tech.difficulty)


def advance_online_interview_after_scoring(
    db: Session,
    *,
    interview: Interview,
    question: Question,
    interviewer_provider: LLMProvider,
) -> Question | None:
    """Choose an adaptive follow-up or the next core question after durable scoring."""
    if not question.answers or question.answers[-1].score is None:
        return None
    score = question.answers[-1].score
    questions = sorted(interview.questions, key=lambda item: item.idx)
    state_meta = dict(interview.settings_json or {})
    if interview.status != "active" or int(state_meta.get("current_idx", 1)) != question.idx:
        return None
    total_followups = int(state_meta.get("total_followups", 0))
    existing_followup = next(
        (item for item in questions if item.parent_question_id == question.id), None
    )
    technical_scores = [
        float(value)
        for value in (
            score.correctness,
            score.depth,
            score.concept_coverage,
        )
        if value is not None
    ]
    needs_followup = (
        question.type != "followup"
        and existing_followup is None
        and total_followups < 3
        and technical_scores
        and statistics.mean(technical_scores) <= 3.0
        and "requires_review" not in (score.flags_json or [])
    )

    next_question = existing_followup
    if needs_followup:
        followup_text = _generate_followup_text(
            question,
            question.answers[-1].text,
            [str(item) for item in (score.weaknesses or [])],
            interviewer_provider,
        )
        for later in sorted(questions, key=lambda item: item.idx, reverse=True):
            if later.idx > question.idx:
                later.idx += 1
        db.flush()
        next_question = Question(
            interview=interview,
            idx=question.idx + 1,
            text=followup_text,
            type="followup",
            resume_ref=question.resume_ref,
            competency=question.competency,
            difficulty=question.difficulty,
            parent_question_id=question.id,
        )
        db.add(next_question)
        db.flush()
        total_followups += 1
    elif next_question is None:
        next_question = next(
            (item for item in questions if item.idx == question.idx + 1), None
        )

    if next_question is not None:
        state_meta["current_idx"] = next_question.idx
        state_meta["total_followups"] = total_followups
        state_meta["num_questions"] = len(questions) + (1 if needs_followup else 0)
        interview.settings_json = state_meta
    else:
        interview.status = "scoring"
        interview.ended_at = interview.ended_at or datetime.now(timezone.utc)
    return next_question


def submit_answer(
    db: Session,
    *,
    interview_id: str,
    user_id: str,
    body: AnswerSubmitRequest,
    provider: LLMProvider,
    settings: Settings,
    interviewer_provider: LLMProvider | None = None,
    delivery_json: dict[str, object] | None = None,
    confidence_score: int | None = None,
    audio_path: str | None = None,
    request_id: str = "-",
) -> AnswerSubmitResponse:
    """Persist candidate answer, evaluate, manage follow-up/adaptation, and advance state."""
    interview = db.get(Interview, interview_id)
    if interview is None:
        raise AppError(404, "INTERVIEW_NOT_FOUND", "Interview not found.")
    if interview.user_id != user_id:
        raise AppError(403, "FORBIDDEN", "You do not have access to this interview.")
    if interview.status != "active":
        raise AppError(
            409,
            "INTERVIEW_NOT_ACTIVE",
            f"Interview cannot accept answers while status is '{interview.status}'.",
        )

    elapsed_s = (datetime.now(timezone.utc) - _ensure_utc(interview.started_at)).total_seconds()
    if elapsed_s > _MAX_INTERVIEW_SECONDS:
        interview.status = "done"
        interview.ended_at = datetime.now(timezone.utc)
        db.commit()
        raise AppError(409, "INTERVIEW_TIMED_OUT", "Maximum 45-minute interview limit reached.")

    questions = sorted(interview.questions, key=lambda q: q.idx)
    state_meta = dict(interview.settings_json or {})
    current_idx = int(state_meta.get("current_idx", 1))
    total_followups = int(state_meta.get("total_followups", 0))

    target_q = next((q for q in questions if q.id == body.question_id), None)
    if target_q is None:
        raise AppError(404, "QUESTION_NOT_FOUND", "Question not found in this interview.")
    if target_q.idx != current_idx or target_q.answers:
        raise AppError(
            409,
            "INVALID_QUESTION_STATE",
            "Submitted question does not match the current active question.",
        )

    clean_text = body.text.strip()
    if not clean_text:
        raise AppError(422, "EMPTY_ANSWER", "Answer text cannot be empty.")

    pending_audio_map = dict(state_meta.get("pending_audio") or {})
    pending_audio = pending_audio_map.pop(target_q.id, None)
    if pending_audio and delivery_json is None:
        delivery_json = pending_audio.get("delivery_json")
        if confidence_score is None:
            raw_conf = pending_audio.get("confidence_score")
            confidence_score = int(raw_conf) if raw_conf is not None else None
        if audio_path is None:
            audio_path = pending_audio.get("audio_path")
        effective_duration = float(body.duration_s or pending_audio.get("duration_s") or 0.0)
    else:
        effective_duration = float(body.duration_s or 0.0)
    state_meta["pending_audio"] = pending_audio_map

    answer = Answer(
        question=target_q,
        text=clean_text,
        raw_transcript=pending_audio.get("raw_transcript") if pending_audio else None,
        confirmed_transcript=clean_text if pending_audio else None,
        audio_path=audio_path,
        duration_s=effective_duration,
        word_count=len(clean_text.split()),
        delivery_json=delivery_json,
    )
    db.add(answer)
    db.flush()

    if settings.llm_mode == "online":
        # Commit the answer and its job together; provider outages cannot lose a turn.
        next_question = next((q for q in questions if q.idx == current_idx + 1), None)
        done = next_question is None
        # Keep the current index until the persisted evaluation chooses a follow-up
        # or advances to the next shared core question.
        state_meta["current_idx"] = current_idx
        interview.settings_json = state_meta
        if done:
            interview.status = "scoring"
            interview.ended_at = datetime.now(timezone.utc)
        enqueue_evaluation_job(
            db, kind="evaluate", idempotency_key=f"answer:{answer.id}",
            interview_id=interview.id,
            payload={"question_id": target_q.id, "done": done},
        )
        db.add(AuditEvent(user_id=user_id, event="answer_submitted",
                          meta_json={"interview_id": interview.id, "question_idx": target_q.idx, "done": done}))
        db.commit()
        return AnswerSubmitResponse(
            done=done,
            next_question=None,
            progress=InterviewProgress(asked=current_idx, total=len(questions)),
        )

    resume_excerpt = ""
    if interview.resume is not None and target_q.resume_ref:
        resume_excerpt = f"Referenced item: {target_q.resume_ref}"

    expected_topics: list[str] = []
    try:
        role_prof = load_role_profile(interview.role)
        for comp in role_prof.competencies:
            if comp.name == target_q.competency:
                expected_topics = comp.topics
                break
    except AppError:
        expected_topics = [target_q.competency]

    with stage_timer(
        "judge",
        interview_id=interview_id,
        question_idx=target_q.idx,
        provider=str(getattr(provider, "provider_name", "unknown")),
        model=settings.resolve_role_model("judge"),
    ):
        (
            clarity,
            depth,
            relevance,
            evidence_map,
            strengths,
            weaknesses,
            judge_provider,
            judge_model,
            prompt_version,
            flags,
        ) = _score_answer_provisional(
            target_q, clean_text, resume_excerpt, expected_topics, provider, request_id
        )

    score = Score(
        answer_id=answer.id,
        clarity=clarity,
        depth=depth,
        relevance=relevance,
        confidence=confidence_score,
        evidence_json=evidence_map,
        strengths=strengths,
        weaknesses=weaknesses,
        judge_provider=judge_provider,
        judge_model=judge_model,
        prompt_version=prompt_version,
        run_count=1,
        flags_json=flags,
    )
    db.add(score)
    db.flush()

    # Follow-up trigger: depth < 3 and followups_used(q) < 1 and total_followups < 3
    followups_for_q = sum(1 for q in questions if q.parent_question_id == target_q.id)
    needs_followup = (
        target_q.type != "followup"
        and depth < 3
        and followups_for_q < 1
        and total_followups < 3
    )

    next_q_obj: Question | None = None
    if needs_followup:
        followup_llm = interviewer_provider or provider
        followup_text = _generate_followup_text(target_q, clean_text, weaknesses, followup_llm)
        followup_prov = str(
            getattr(followup_llm, "last_provider", getattr(followup_llm, "provider_name", ""))
        )
        if followup_prov == "mock":
            state_meta["used_mock_interviewer"] = True
        # Shift subsequent questions' idx by +1 to keep ordered progression
        for later in sorted(questions, key=lambda q: q.idx, reverse=True):
            if later.idx > current_idx:
                later.idx += 1
        db.flush()

        followup_q = Question(
            interview_id=interview.id,
            idx=current_idx + 1,
            text=followup_text,
            type="followup",
            resume_ref=target_q.resume_ref,
            competency=target_q.competency,
            difficulty=target_q.difficulty,
            parent_question_id=target_q.id,
        )
        db.add(followup_q)
        db.flush()
        total_followups += 1
        next_q_obj = followup_q
        questions.append(followup_q)
    else:
        _adapt_upcoming_difficulty(questions, current_idx)
        next_q_obj = next(
            (q for q in sorted(questions, key=lambda item: item.idx) if q.idx == current_idx + 1),
            None,
        )

    total_questions = len(questions)
    if next_q_obj is not None:
        state_meta["current_idx"] = next_q_obj.idx
        state_meta["total_followups"] = total_followups
        state_meta["num_questions"] = total_questions
        interview.settings_json = state_meta
        done = False
        asked_count = next_q_obj.idx
    else:
        state_meta["current_idx"] = current_idx
        state_meta["total_followups"] = total_followups
        state_meta["num_questions"] = total_questions
        interview.settings_json = state_meta
        interview.status = "scoring"
        interview.ended_at = datetime.now(timezone.utc)
        done = True
        asked_count = total_questions

    db.add(
        AuditEvent(
            user_id=user_id,
            event="answer_submitted",
            meta_json={"interview_id": interview.id, "question_idx": target_q.idx, "done": done},
        )
    )
    db.commit()

    feedback = (
        LiveFeedback(
            clarity=clarity,
            depth=depth,
            relevance=relevance,
            strengths=strengths,
            weaknesses=weaknesses,
        )
        if settings.show_live_feedback
        else None
    )

    return AnswerSubmitResponse(
        done=done,
        next_question=_to_question_out(next_q_obj) if next_q_obj is not None else None,
        progress=InterviewProgress(asked=asked_count, total=total_questions),
        feedback=feedback,
    )


def get_interview_status(
    db: Session, *, interview_id: str, user_id: str
) -> InterviewStatusResponse:
    """Return full persisted status, questions, and progress for an interview."""
    interview = db.get(Interview, interview_id)
    if interview is None:
        raise AppError(404, "INTERVIEW_NOT_FOUND", "Interview not found.")
    if interview.user_id != user_id:
        raise AppError(403, "FORBIDDEN", "You do not have access to this interview.")

    questions = sorted(interview.questions, key=lambda q: q.idx)
    current_idx = int((interview.settings_json or {}).get("current_idx", 1))
    current_q = next((q for q in questions if q.idx == current_idx and not q.answers), None)
    answered_count = sum(1 for q in questions if q.answers)
    asked = current_q.idx if current_q is not None else answered_count
    preparation_message = None
    if interview.status == "active" and current_q is None:
        pending_job = db.scalar(select(EvaluationJob).where(
            EvaluationJob.interview_id == interview_id,
            EvaluationJob.status.in_(["queued", "running"]),
        ).order_by(EvaluationJob.available_at))
        preparation_message = "Your answer is saved. Preparing your next question."
        if pending_job is not None and pending_job.last_error_code:
            preparation_message = "Your answer is saved. Processing is paused and will retry automatically. You can return from History."

    return InterviewStatusResponse(
        interview_id=interview.id,
        role=interview.role,
        level=interview.level,
        mode=interview.mode,
        status=interview.status,
        progress=InterviewProgress(asked=asked, total=len(questions)),
        current_question=_to_question_out(current_q) if current_q is not None else None,
        preparation_message=preparation_message,
        questions=[_to_question_out(q) for q in questions],
        started_at=interview.started_at,
        ended_at=interview.ended_at,
    )


def finish_interview(db: Session, *, interview_id: str, user_id: str, commit: bool = True) -> Interview:
    """End an interview early and mark it ready for reporting."""
    interview = db.get(Interview, interview_id)
    if interview is None:
        raise AppError(404, "INTERVIEW_NOT_FOUND", "Interview not found.")
    if interview.user_id != user_id:
        raise AppError(403, "FORBIDDEN", "You do not have access to this interview.")

    if interview.status not in ("done", "scoring"):
        interview.status = "scoring"
        interview.ended_at = datetime.now(timezone.utc)
        db.add(
            AuditEvent(
                user_id=user_id,
                event="interview_finished",
                meta_json={"interview_id": interview.id},
            )
        )
        if commit:
            db.commit()
            db.refresh(interview)
    return interview
