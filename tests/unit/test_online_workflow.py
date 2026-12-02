"""Online scoring, evidence validation, saved turns and quota pause regression tests."""

import json
from datetime import datetime, timezone

import pytest
from sqlalchemy import select

from app.config import Settings
from app.db.models import Answer, EvaluationJob, Interview, Question, Score, User
from app.db.session import create_session_factory, init_db
from app.llm.base import LLMOutputError, LLMQuotaError, LLMResult
from app.schemas.interview import AnswerSubmitRequest
from app.services.aggregator import compute_online_score
from app.services.interview_engine import advance_online_interview_after_scoring, submit_answer
from app.services.job_worker import process_next_job
from app.services.online_judge import evaluate_online


class JudgeStub:
    def __init__(self, *, invalid_quote=False, invalid_source=False):
        self.invalid_quote = invalid_quote
        self.invalid_source = invalid_source

    def generate(self, messages, **kwargs):
        data = json.loads(messages[1]["content"])
        answer = data["confirmed_answer"]
        dim = {"score": 4, "evidence": "invented evidence" if self.invalid_quote else answer,
               "reason": "Relevant technical explanation"}
        output = {name: dim for name in ("correctness", "depth", "relevance", "concept_coverage", "practical_understanding", "clarity")}
        output.update(reference_ids=["made-up-source"] if self.invalid_source else [], factual_errors=[],
                      strengths=["Clear definition"], weaknesses=[], requires_review=False)
        return LLMResult(text=json.dumps(output), provider="groq", model="openai/gpt-oss-120b")


class FollowupStub:
    provider_name = "groq"

    def generate(self, messages, **kwargs):
        return LLMResult(
            text="Which failure mode would you test first, and why?",
            provider="groq",
            model="qwen/qwen3.8-27b",
        )


def test_online_judge_accepts_short_correct_answer_and_flags_missing_references():
    result = evaluate_online("What is HTTP?", "HTTP transfers web resources.", ["HTTP"], JudgeStub(), Settings(_env_file=None))
    assert result.correctness == 4
    assert result.prompt_version == "judge-v4.1"
    assert "requires_review" in result.flags


@pytest.mark.parametrize("kwargs", [{"invalid_quote": True}, {"invalid_source": True}])
def test_online_judge_rejects_fabricated_evidence(kwargs):
    with pytest.raises(LLMOutputError):
        evaluate_online("What is HTTP?", "HTTP transfers resources.", ["HTTP"], JudgeStub(**kwargs), Settings(_env_file=None))


def test_online_weighting_excludes_voice_confidence_and_renormalizes_inapplicable():
    scores = dict(correctness=4, depth=4, relevance=4, concept_coverage=4, practical_understanding=None, clarity=4)
    assert compute_online_score({**scores, "confidence": 1}) == 80
    assert compute_online_score({**scores, "confidence": 5}) == 80


def test_online_scoring_inserts_one_targeted_followup_before_next_core_question(tmp_path):
    cfg = Settings(_env_file=None, database_url=f"sqlite:///{tmp_path / 'adaptive.db'}")
    factory = create_session_factory(init_db(cfg))
    with factory() as db:
        user = User(is_guest=True, email="adaptive@example.invalid", password_hash="unused")
        db.add(user)
        db.flush()
        interview = Interview(
            user_id=user.id, role="genai_engineer", level="junior", status="active",
            settings_json={"current_idx": 1, "total_followups": 0, "num_questions": 2},
        )
        db.add(interview)
        db.flush()
        first = Question(interview_id=interview.id, idx=1, text="Explain RAG failures.",
                         type="technical", competency="RAG", difficulty="medium")
        second = Question(interview_id=interview.id, idx=2, text="Explain model monitoring.",
                          type="technical", competency="MLOps", difficulty="medium")
        db.add_all([first, second])
        db.flush()
        answer = Answer(question_id=first.id, text="It sometimes fails.")
        db.add(answer)
        db.flush()
        db.add(Score(answer_id=answer.id, clarity=3, depth=2, relevance=3,
                     correctness=2, concept_coverage=2, practical_understanding=1,
                     evidence_json={}, strengths=[], weaknesses=["Missing failure analysis"],
                     judge_provider="groq", judge_model="judge", prompt_version="v4", run_count=1,
                     flags_json=[]))
        db.commit()
        db.expire_all()
        interview = db.get(Interview, interview.id)
        first = db.get(Question, first.id)
        followup = advance_online_interview_after_scoring(
            db, interview=interview, question=first, interviewer_provider=FollowupStub()
        )
        db.commit()
        assert followup is not None and followup.type == "followup"
        assert followup.parent_question_id == first.id
        assert followup.idx == 2
        assert second.idx == 3
        assert interview.settings_json["current_idx"] == 2

        again = advance_online_interview_after_scoring(
            db, interview=interview, question=first, interviewer_provider=FollowupStub()
        )
        assert again is None
        assert len([q for q in interview.questions if q.parent_question_id == first.id]) == 1


def test_online_answer_survives_quota_pause_and_restart(tmp_path, monkeypatch):
    cfg = Settings(_env_file=None, llm_mode="online", privacy_mode="cloud", groq_api_key="test",
                   groq_free_tier_confirmed=True, database_url=f"sqlite:///{tmp_path / 'saved.db'}")
    factory = create_session_factory(init_db(cfg))
    with factory() as db:
        user = User(is_guest=True, email="test@example.invalid", password_hash="unused")
        db.add(user)
        db.flush()
        interview = Interview(user_id=user.id, role="genai_engineer", level="junior", status="active",
                              settings_json={"current_idx": 1})
        db.add(interview)
        db.flush()
        question = Question(interview_id=interview.id, idx=1, text="Explain HTTP semantics.", type="technical", competency="Backend")
        db.add(question)
        db.commit()
        result = submit_answer(db, interview_id=interview.id, user_id=user.id,
            body=AnswerSubmitRequest(question_id=question.id, text="HTTP transfers web resources."),
            provider=JudgeStub(), settings=cfg)
        assert result.done
    # A new session/process sees both the saved answer and the queued work.
    with factory() as db:
        assert db.scalar(select(Answer)).text == "HTTP transfers web resources."
        assert db.scalar(select(EvaluationJob)).status == "queued"

    def quota_failure(*args, **kwargs):
        raise LLMQuotaError("Free quota exhausted")
    monkeypatch.setattr("app.api.v1.interviews._run_background_post_answer", quota_failure)
    assert process_next_job(cfg)
    with factory() as db:
        job = db.scalar(select(EvaluationJob))
        assert job.status == "queued"
        assert job.attempts == 0
        assert job.last_error_code == "LLMQuotaError"
        job.available_at = datetime.now(timezone.utc)
        db.commit()
    monkeypatch.setattr("app.api.v1.interviews._run_background_post_answer", lambda *args: None)
    assert process_next_job(cfg)
    with factory() as db:
        assert db.scalar(select(EvaluationJob)).status == "succeeded"


def test_saved_online_job_scores_advances_and_does_not_reopen_finished_interview(tmp_path, monkeypatch):
    from app.api.v1.interviews import _run_background_post_answer
    from app.services.interview_engine import get_interview_status
    from app.services.judge import JudgeEvaluation

    cfg = Settings(_env_file=None, llm_mode="online", privacy_mode="cloud", groq_api_key="test",
                   groq_free_tier_confirmed=True, database_url=f"sqlite:///{tmp_path / 'worker.db'}")
    factory = create_session_factory(init_db(cfg))
    with factory() as db:
        user = User(is_guest=True, email="worker@example.invalid", password_hash="unused")
        db.add(user)
        db.flush()
        interview = Interview(user_id=user.id, role="genai_engineer", level="junior", status="active",
                              settings_json={"current_idx": 1, "num_questions": 2})
        db.add(interview)
        db.flush()
        first = Question(interview_id=interview.id, idx=1, text="Explain RAG failures.",
                         type="technical", competency="RAG")
        second = Question(interview_id=interview.id, idx=2, text="Explain model monitoring.",
                          type="technical", competency="MLOps")
        db.add_all([first, second])
        db.commit()
        result = submit_answer(db, interview_id=interview.id, user_id=user.id,
            body=AnswerSubmitRequest(question_id=first.id, text="I would test retrieval separately."),
            provider=JudgeStub(), settings=cfg)
        assert not result.done and result.next_question is None
        pending = get_interview_status(db, interview_id=interview.id, user_id=user.id)
        assert pending.current_question is None and pending.preparation_message
        interview_id, user_id, first_id = interview.id, user.id, first.id

    monkeypatch.setattr("app.api.v1.interviews.build_llm_router", lambda *a, **k: FollowupStub())
    monkeypatch.setattr("app.api.v1.interviews.judge_answer_full_detailed", lambda **kwargs: JudgeEvaluation(
        clarity=4, depth=2, relevance=4, correctness=3, concept_coverage=2, practical_understanding=2,
        evidence={"depth": "test retrieval"}, strengths=[], weaknesses=["Explain failure modes"],
        judge_provider="groq", judge_model="test-judge", prompt_version="judge-v4.1", run_count=1, flags=[],
    ))
    _run_background_post_answer(interview_id, cfg, False, first_id)
    with factory() as db:
        active = get_interview_status(db, interview_id=interview_id, user_id=user_id)
        assert active.current_question is not None and active.current_question.type == "followup"
        interview = db.get(Interview, interview_id)
        interview.status = "scoring"
        interview.ended_at = datetime.now(timezone.utc)
        db.commit()
    _run_background_post_answer(interview_id, cfg, False, first_id)
    with factory() as db:
        assert db.get(Interview, interview_id).status == "scoring"
        assert len(db.get(Interview, interview_id).questions) == 3
