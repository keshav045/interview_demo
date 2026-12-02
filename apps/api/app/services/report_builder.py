"""Idempotent evaluation report builder, coach validator, and PDF orchestration (Section 12)."""

import json
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.core.errors import AppError
from app.core.logging import get_logger
from app.core.timing import stage_timer
from app.db.models import Answer, AuditEvent, Interview, Question, Report, Score
from app.llm.base import LLMOutputError, LLMProvider, generate_model
from app.llm.router import build_llm_router
from app.prompts import load_prompt
from app.schemas.report import (
    ActionItem,
    CoachOutput,
    ReportDelivery,
    ReportDimensions,
    ReportMeta,
    ReportOverall,
    ReportPayload,
    ReportQuestionBlock,
    ReportQuestionScores,
    ReportSkills,
)
from app.schemas.resume import ResumeProfile
from app.services.aggregator import aggregate_interview_scores
from app.services.judge import judge_answer_full_detailed
from app.services.pdf_report import render_report_pdf
from app.services.role_loader import RoleProfile, load_role_profile

_logger = get_logger(__name__)

_Q_REF_RE = re.compile(r"\bQ(\d+)\b|\bquestion\s+(\d+)\b", re.IGNORECASE)
_GENERIC_ADVICE_PATTERNS = (
    re.compile(r"\bpractice more\b", re.IGNORECASE),
    re.compile(r"\bstudy more\b", re.IGNORECASE),
    re.compile(r"\bwork harder\b", re.IGNORECASE),
    re.compile(r"\bkeep practicing\b", re.IGNORECASE),
    re.compile(r"\bimprove your skills\b", re.IGNORECASE),
    re.compile(r"\bdo better\b", re.IGNORECASE),
    re.compile(r"\bbe more confident\b", re.IGNORECASE),
)


def _has_generic_phrase(text: str) -> bool:
    return any(pattern.search(text) for pattern in _GENERIC_ADVICE_PATTERNS)


def _mentions_question_or_skill(
    text: str,
    valid_q_indices: set[int],
    skills: list[str],
) -> bool:
    for match in _Q_REF_RE.finditer(text):
        idx_str = match.group(1) or match.group(2)
        if idx_str and int(idx_str) in valid_q_indices:
            return True

    lower = text.lower()
    for skill in skills:
        clean = skill.strip().lower()
        if clean and re.search(rf"(?<![a-z0-9]){re.escape(clean)}(?![a-z0-9])", lower):
            return True
    return False


def validate_coach_output(
    coach: CoachOutput,
    *,
    valid_q_indices: list[int],
    missing_skills: list[str],
    matched_skills: list[str],
) -> list[str]:
    """Validate that every coaching claim links to a question index or skill and avoids generic advice."""
    errors: list[str] = []
    q_set = set(valid_q_indices)
    all_skills = list(dict.fromkeys([*missing_skills, *matched_skills]))

    for i, s in enumerate(coach.strengths, start=1):
        if _has_generic_phrase(s):
            errors.append(f"strength[{i}] contains generic advice")
        elif q_set or all_skills:
            if not _mentions_question_or_skill(s, q_set, all_skills):
                errors.append(f"strength[{i}] does not cite a question index or skill")

    for i, g in enumerate(coach.gaps, start=1):
        if _has_generic_phrase(g):
            errors.append(f"gap[{i}] contains generic advice")
        elif q_set or all_skills:
            if not _mentions_question_or_skill(g, q_set, all_skills):
                errors.append(f"gap[{i}] does not cite a question index or skill")

    for i, item in enumerate(coach.action_plan, start=1):
        combined = f"{item.task} {item.done_when}"
        if _has_generic_phrase(combined):
            errors.append(f"action_plan[{i}] contains generic advice")
            continue
        valid_q_link = item.linked_question_idx is not None and (
            not q_set or item.linked_question_idx in q_set
        )
        if not valid_q_link and (q_set or all_skills):
            if not _mentions_question_or_skill(combined, q_set, all_skills):
                errors.append(f"action_plan[{i}] does not link to a question index or skill")

    return errors


def _build_fallback_coach(
    question_blocks: list[ReportQuestionBlock],
    missing_skills: list[str],
    matched_skills: list[str],
) -> CoachOutput:
    """Construct strictly linked coaching points when LLM coaching output fails validation."""
    strengths: list[str] = []
    gaps: list[str] = []
    actions: list[ActionItem] = []

    sorted_by_depth = sorted(
        question_blocks,
        key=lambda qb: (qb.scores.depth, qb.scores.clarity, -qb.idx),
        reverse=True,
    )
    for qb in sorted_by_depth[:3]:
        s_txt = qb.strengths[0] if qb.strengths else "Addressed core prompt clearly."
        strengths.append(f"Q{qb.idx}: {s_txt}")

    if not strengths:
        first_skill = matched_skills[0] if matched_skills else "core fundamentals"
        strengths.append(f"Resume background demonstrates foundational familiarity with {first_skill}.")

    for skill in missing_skills[:2]:
        gaps.append(f"Missing required role skill on resume profile: {skill}.")

    weakest = sorted(
        question_blocks,
        key=lambda qb: (qb.scores.depth + qb.scores.clarity, qb.idx),
    )
    for qb in weakest[:2]:
        w_txt = qb.weaknesses[0] if qb.weaknesses else "Expand on trade-offs and edge cases."
        gaps.append(f"Q{qb.idx} ({qb.competency}): {w_txt}")

    if not gaps:
        first_missing = missing_skills[0] if missing_skills else "system edge cases"
        gaps.append(f"Deepen production examples covering {first_missing}.")

    if weakest:
        q_low = weakest[0]
        actions.append(
            ActionItem(
                day=1,
                task=(
                    f"Write and rehearse a structured 2-minute answer for Q{q_low.idx} "
                    f"({q_low.competency}) covering constraints, trade-offs, and metrics."
                ),
                linked_question_idx=q_low.idx,
                done_when=(
                    f"Recorded Q{q_low.idx} answer cites 2 concrete trade-offs and 1 quantitative benchmark."
                ),
            )
        )
    if missing_skills:
        skill = missing_skills[0]
        q_ref = weakest[0].idx if weakest else None
        actions.append(
            ActionItem(
                day=3,
                task=f"Build a minimal reproducible demo using {skill} and document failure handling.",
                linked_question_idx=q_ref,
                done_when=f"{skill} sample executes cleanly with automated verification tests passing.",
            )
        )
    if not actions:
        skill = matched_skills[0] if matched_skills else "system design"
        actions.append(
            ActionItem(
                day=2,
                task=f"Prepare 3 STAR architecture breakdowns highlighting {skill} trade-offs.",
                linked_question_idx=question_blocks[0].idx if question_blocks else None,
                done_when=f"Completed 3 written {skill} notes with measurable latency or reliability impact.",
            )
        )

    return CoachOutput(strengths=strengths[:3], gaps=gaps[:3], action_plan=actions[:7])


def _build_better_answer_outline(
    competency: str,
    topics: list[str],
    weaknesses: list[str],
    resume_ref: str | None,
) -> list[str]:
    topic_focus = ", ".join(topics[:3]) if topics else competency
    outline = [
        f"Define the core requirement, constraints, and workload profile for {topic_focus}.",
        "Compare two architectural or algorithmic alternatives with concrete trade-offs (latency, memory, reliability).",
    ]
    if resume_ref:
        outline.append(
            f"Anchor decisions in your {resume_ref} project with before/after metrics and failure recovery steps."
        )
    elif weaknesses:
        outline.append(f"Address evaluator gap directly: {weaknesses[0]}")
    else:
        outline.append("Close with production monitoring signals and edge-case validation.")
    return outline


def _ensure_answer_score(
    db: Session,
    q: Question,
    ans: Answer,
    comp_topics: dict[str, list[str]],
    provider: LLMProvider,
    settings: Settings,
) -> Score:
    if ans.score is not None:
        return ans.score

    topics = comp_topics.get(q.competency, [q.competency])
    excerpt = f"Referenced item: {q.resume_ref}" if q.resume_ref else ""
    eval_res = judge_answer_full_detailed(
        question_text=q.text,
        answer_text=ans.text,
        expected_topics=topics,
        resume_excerpt=excerpt,
        provider=provider,
        settings=settings,
    )
    confidence: int | None = None
    if isinstance(ans.delivery_json, dict) and ans.delivery_json.get("confidence_score") is not None:
        confidence = int(ans.delivery_json["confidence_score"])

    score = Score(
        answer_id=ans.id,
        clarity=eval_res.clarity,
        depth=eval_res.depth,
        relevance=eval_res.relevance,
        correctness=eval_res.correctness,
        concept_coverage=eval_res.concept_coverage,
        practical_understanding=eval_res.practical_understanding,
        confidence=confidence,
        evidence_json=eval_res.evidence,
        strengths=eval_res.strengths,
        weaknesses=eval_res.weaknesses,
        judge_provider=eval_res.judge_provider,
        judge_model=eval_res.judge_model,
        prompt_version=eval_res.prompt_version,
        run_count=eval_res.run_count,
        flags_json=eval_res.flags,
    )
    db.add(score)
    db.flush()
    return score


def _generate_coach_feedback(
    *,
    payload_input: dict[str, Any],
    question_blocks: list[ReportQuestionBlock],
    missing_skills: list[str],
    matched_skills: list[str],
    provider: LLMProvider,
) -> tuple[CoachOutput, str, str, str]:
    prompt_version, sys_text, user_tpl = load_prompt("coach")
    valid_q_indices = [qb.idx for qb in question_blocks]
    schema_txt = json.dumps(CoachOutput.model_json_schema(), ensure_ascii=True)
    structured_txt = json.dumps(payload_input, ensure_ascii=True)
    user_msg = user_tpl.format(structured_input=structured_txt, schema=schema_txt)
    messages = [
        {"role": "system", "content": sys_text},
        {"role": "user", "content": user_msg},
    ]

    last_provider = str(getattr(provider, "provider_name", "unknown"))
    last_model = str(getattr(provider, "model", getattr(provider, "model_name", "unknown")))

    try:
        coach_out, llm_res = generate_model(
            CoachOutput,
            provider,
            messages,
            temperature=0.0,
            max_tokens=900,
            prompt_version=prompt_version,
        )
        last_provider = llm_res.provider
        last_model = llm_res.model
        errors = validate_coach_output(
            coach_out,
            valid_q_indices=valid_q_indices,
            missing_skills=missing_skills,
            matched_skills=matched_skills,
        )
        if not errors:
            return coach_out, prompt_version, last_provider, last_model

        repair_prompt = (
            "Validation rejected items: "
            + "; ".join(errors)
            + ". Rewrite so EVERY strength, gap, and action_item explicitly cites a question index (like Q1) "
            "or a matched/missing skill, with no generic advice."
        )
        coach_out, llm_res = generate_model(
            CoachOutput,
            provider,
            [
                *messages,
                {"role": "assistant", "content": coach_out.model_dump_json()},
                {"role": "user", "content": repair_prompt},
            ],
            temperature=0.0,
            max_tokens=900,
            prompt_version=prompt_version,
        )
        last_provider = llm_res.provider
        last_model = llm_res.model
        if not validate_coach_output(
            coach_out,
            valid_q_indices=valid_q_indices,
            missing_skills=missing_skills,
            matched_skills=matched_skills,
        ):
            return coach_out, prompt_version, last_provider, last_model
    except LLMOutputError as exc:
        _logger.warning("coach_schema_failed", reason=str(exc))

    return (
        _build_fallback_coach(question_blocks, missing_skills, matched_skills),
        prompt_version,
        last_provider,
        last_model,
    )


def get_report_pdf_path(settings: Settings, interview_id: str) -> Path:
    """Compute canonical storage path for an interview PDF report."""
    safe_id = re.sub(r"[^A-Za-z0-9_-]", "", interview_id)
    if not safe_id:
        raise AppError(400, "INVALID_INTERVIEW_ID", "Invalid interview identifier.")
    reports_dir = Path(settings.storage_dir).resolve() / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    return reports_dir / f"interview_{safe_id}.pdf"


def build_and_store_report(
    db: Session,
    *,
    interview_id: str,
    settings: Settings | None = None,
    provider: LLMProvider | None = None,
) -> tuple[ReportPayload, Path]:
    """Idempotently build JSON + PDF evaluation report and mark interview done."""
    cfg = settings or get_settings()
    interview = db.get(Interview, interview_id)
    if interview is None:
        raise AppError(404, "INTERVIEW_NOT_FOUND", "Interview not found.")

    existing = db.scalar(select(Report).where(Report.interview_id == interview_id))
    if existing is not None:
        payload = ReportPayload.model_validate(existing.report_json)
        pdf_path = Path(existing.pdf_path) if existing.pdf_path else get_report_pdf_path(cfg, interview.id)
        if not pdf_path.exists():
            render_report_pdf(payload, pdf_path)
            existing.pdf_path = str(pdf_path)
        if interview.status != "done":
            interview.status = "done"
            interview.ended_at = interview.ended_at or datetime.now(timezone.utc)
        db.commit()
        return payload, pdf_path

    role_prof: RoleProfile = load_role_profile(interview.role)
    comp_topics = {c.name: c.topics for c in role_prof.competencies}
    profile = (
        ResumeProfile.model_validate(interview.resume.profile_json)
        if interview.resume is not None and interview.resume.profile_json
        else ResumeProfile(parse_confidence=0.0)
    )

    llm_judge = provider or build_llm_router(cfg, role="judge")
    state_meta = dict(interview.settings_json or {})
    interviewer_provider = str(
        state_meta.get("interviewer_provider") or cfg.resolve_role_provider("interviewer")
    )
    interviewer_model = str(
        state_meta.get("interviewer_model") or cfg.resolve_role_model("interviewer")
    )

    with stage_timer(
        "report",
        interview_id=interview_id,
        provider=str(getattr(llm_judge, "provider_name", cfg.resolve_role_provider("judge"))),
        model=cfg.resolve_role_model("judge"),
    ):
        questions = sorted(interview.questions, key=lambda q: q.idx)
        scored_questions: list[dict[str, Any]] = []
        question_blocks: list[ReportQuestionBlock] = []
        wpm_vals: list[float] = []
        filler_vals: list[float] = []
        hedge_vals: list[float] = []
        long_pauses_total = 0

        judge_providers: list[str] = []
        judge_models: list[str] = []
        prompt_versions: list[str] = []
        run_counts: list[int] = []

        for q in questions:
            if not q.answers:
                continue
            ans: Answer = q.answers[-1]
            score = _ensure_answer_score(db, q, ans, comp_topics, llm_judge, cfg)

            judge_providers.append(score.judge_provider)
            judge_models.append(score.judge_model)
            prompt_versions.append(score.prompt_version)
            run_counts.append(score.run_count)

            scored_questions.append(
                {
                    "idx": q.idx,
                    "type": q.type,
                    "competency": q.competency,
                    "clarity": score.clarity,
                    "depth": score.depth,
                    "relevance": score.relevance,
                    "correctness": score.correctness,
                    "concept_coverage": score.concept_coverage,
                    "practical_understanding": score.practical_understanding,
                    "confidence": score.confidence,
                }
            )

            if isinstance(ans.delivery_json, dict) and ans.delivery_json:
                wpm_vals.append(float(ans.delivery_json.get("words_per_minute", 0.0)))
                filler_vals.append(float(ans.delivery_json.get("filler_rate", 0.0)))
                hedge_vals.append(float(ans.delivery_json.get("hedge_rate", 0.0)))
                long_pauses_total += int(ans.delivery_json.get("pause_count_long", 0))

            clean_ans = " ".join(ans.text.split())
            excerpt = clean_ans if len(clean_ans) <= 220 else clean_ans[:217].rstrip() + "..."
            topics = comp_topics.get(q.competency, [q.competency])

            question_blocks.append(
                ReportQuestionBlock(
                    idx=q.idx,
                    type=q.type,
                    competency=q.competency,
                    question=q.text,
                    answer_excerpt=excerpt,
                    scores=ReportQuestionScores(
                        clarity=score.clarity,
                        depth=score.depth,
                        relevance=score.relevance,
                        correctness=score.correctness,
                        concept_coverage=score.concept_coverage,
                        practical_understanding=score.practical_understanding,
                        confidence=score.confidence,
                    ),
                    evidence={str(k): str(v) for k, v in (score.evidence_json or {}).items() if v and k not in {"reference_ids", "factual_errors"}},
                    reference_ids=[x.strip() for x in str((score.evidence_json or {}).get("reference_ids", "")).split(",") if x.strip()],
                    factual_errors=[x.strip() for x in str((score.evidence_json or {}).get("factual_errors", "")).split(";") if x.strip()],
                    strengths=[str(x) for x in (score.strengths or [])],
                    weaknesses=[str(x) for x in (score.weaknesses or [])],
                    flags=[str(x) for x in (score.flags_json or [])],
                    better_answer_outline=_build_better_answer_outline(
                        q.competency,
                        topics,
                        [str(x) for x in (score.weaknesses or [])],
                        q.resume_ref,
                    ),
                )
            )

        agg = aggregate_interview_scores(scored_questions, profile, role_prof)
        overall = ReportOverall.model_validate(agg["overall"])
        dimensions = ReportDimensions.model_validate(agg["dimensions"])
        skills = ReportSkills.model_validate(agg["skills"])

        delivery: ReportDelivery | None = None
        if interview.mode == "voice" or wpm_vals:
            if wpm_vals:
                delivery = ReportDelivery(
                    avg_wpm=round(statistics.mean(wpm_vals), 2),
                    filler_rate=round(statistics.mean(filler_vals), 2),
                    long_pauses=long_pauses_total,
                    hedge_rate=round(statistics.mean(hedge_vals), 2),
                )
            elif interview.mode == "voice":
                delivery = ReportDelivery(avg_wpm=0.0, filler_rate=0.0, long_pauses=0, hedge_rate=0.0)

        coach_input = {
            "role": {"id": role_prof.id, "title": role_prof.title, "level": interview.level},
            "overall": overall.model_dump(),
            "dimensions": dimensions.model_dump(),
            "skills": skills.model_dump(),
            "delivery": delivery.model_dump() if delivery is not None else None,
            "questions": [
                {
                    "idx": qb.idx,
                    "type": qb.type,
                    "competency": qb.competency,
                    "scores": qb.scores.model_dump(),
                    "evidence": qb.evidence,
                    "strengths": qb.strengths,
                    "weaknesses": qb.weaknesses,
                }
                for qb in question_blocks
            ],
        }

        coach_out, coach_prompt_version, coach_provider, _coach_model = _generate_coach_feedback(
            payload_input=coach_input,
            question_blocks=question_blocks,
            missing_skills=skills.missing,
            matched_skills=skills.matched,
            provider=llm_judge,
        )

        llm_judge_provs = [p for p in judge_providers if p and p != "rule-gate"]
        resolved_judge_provider = (
            "mock"
            if "mock" in llm_judge_provs
            else (llm_judge_provs[0] if llm_judge_provs else coach_provider)
        )
        llm_judge_models = [m for m in judge_models if m and m != "rule-gate"]
        resolved_judge_model = (
            llm_judge_models[0] if llm_judge_models else cfg.resolve_role_model("judge")
        )
        used_mock = bool(
            state_meta.get("used_mock_interviewer")
            or interviewer_provider == "mock"
            or coach_provider == "mock"
            or "mock" in judge_providers
        )

        payload = ReportPayload(
            interview_id=interview.id,
            role=interview.role,
            role_title=role_prof.title,
            level=interview.level,
            generated_at=datetime.now(timezone.utc),
            mode=interview.mode,
            overall=overall,
            dimensions=dimensions,
            questions=question_blocks,
            delivery=delivery,
            skills=skills,
            strengths=coach_out.strengths[:3],
            gaps=coach_out.gaps[:3],
            action_plan=sorted(coach_out.action_plan, key=lambda item: item.day),
            mock_warning=(
                "Generated with the mock provider - not a real evaluation" if used_mock else None
            ),
            meta=ReportMeta(
                judge_provider=resolved_judge_provider,
                judge_model=resolved_judge_model,
                interviewer_provider=interviewer_provider,
                interviewer_model=interviewer_model,
                prompt_version=prompt_versions[0] if prompt_versions else "judge-v1",
                judge_runs=max(run_counts) if run_counts else cfg.judge_runs,
                coach_prompt_version=coach_prompt_version,
                used_mock=used_mock,
            ),
        )

        pdf_path = get_report_pdf_path(cfg, interview.id)
        render_report_pdf(payload, pdf_path)

    report_row = Report(
        interview_id=interview.id,
        report_json=payload.model_dump(mode="json"),
        pdf_path=str(pdf_path),
        overall_score=float(payload.overall.role_fit_score),
    )
    db.add(report_row)
    interview.status = "done"
    interview.ended_at = interview.ended_at or datetime.now(timezone.utc)
    db.add(
        AuditEvent(
            user_id=interview.user_id,
            event="report_generated",
            meta_json={
                "interview_id": interview.id,
                "overall_score": payload.overall.role_fit_score,
            },
        )
    )
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        race_existing = db.scalar(select(Report).where(Report.interview_id == interview_id))
        if race_existing is not None:
            race_payload = ReportPayload.model_validate(race_existing.report_json)
            race_pdf = (
                Path(race_existing.pdf_path)
                if race_existing.pdf_path
                else get_report_pdf_path(cfg, interview.id)
            )
            return race_payload, race_pdf
        raise

    return payload, pdf_path
