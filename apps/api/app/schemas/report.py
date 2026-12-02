"""Pydantic schemas for InterviewX evaluation reports and coaching plan (Section 12.1)."""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class ReportOverall(BaseModel):
    """Top-level interview and role-fit summary scores."""

    role_fit_score: int = Field(ge=0, le=100)
    band: str
    interview_score: int = Field(ge=0, le=100)
    skill_coverage: float = Field(ge=0.0, le=1.0)


class ReportDimensions(BaseModel):
    """Mean dimension ratings across answered questions (1..5 scale)."""

    clarity: float = Field(ge=0.0, le=5.0)
    depth: float = Field(ge=0.0, le=5.0)
    relevance: float = Field(ge=0.0, le=5.0)
    confidence: Optional[float] = Field(default=None, ge=1.0, le=5.0)
    correctness: float | None = Field(default=None, ge=0, le=5)
    concept_coverage: float | None = Field(default=None, ge=0, le=5)
    practical_understanding: float | None = Field(default=None, ge=0, le=5)


class ReportQuestionScores(BaseModel):
    """Per-question dimension scores (1..5)."""

    clarity: int = Field(ge=0, le=5)
    depth: int = Field(ge=0, le=5)
    relevance: int = Field(ge=0, le=5)
    correctness: float | None = Field(default=None, ge=0, le=5)
    concept_coverage: float | None = Field(default=None, ge=0, le=5)
    practical_understanding: float | None = Field(default=None, ge=0, le=5)
    confidence: Optional[int] = Field(default=None, ge=1, le=5)


class ReportQuestionBlock(BaseModel):
    """Single evaluated question breakdown in the report."""

    idx: int
    type: str
    competency: str
    question: str
    answer_excerpt: str
    scores: ReportQuestionScores
    evidence: dict[str, str] = {}
    reference_ids: list[str] = []
    factual_errors: list[str] = []
    strengths: list[str] = []
    weaknesses: list[str] = []
    flags: list[str] = []
    better_answer_outline: list[str] = []


class ReportDelivery(BaseModel):
    """Aggregated delivery metrics for voice interviews."""

    avg_wpm: float
    filler_rate: float
    long_pauses: int
    hedge_rate: float


class ReportSkills(BaseModel):
    """Matched vs missing role required skills derived from ResumeProfile."""

    matched: list[str] = []
    missing: list[str] = []


class ActionItem(BaseModel):
    """Measurable 7-day coaching action linked to a question or missing skill."""

    day: int = Field(ge=1, le=7)
    task: str = Field(min_length=5, max_length=350)
    linked_question_idx: Optional[int] = Field(default=None, ge=1)
    done_when: str = Field(min_length=5, max_length=350)


class CoachOutput(BaseModel):
    """Structured coaching output validated from the coach LLM prompt."""

    strengths: list[str] = Field(min_length=1, max_length=5)
    gaps: list[str] = Field(min_length=1, max_length=5)
    action_plan: list[ActionItem] = Field(min_length=1, max_length=7)


class ReportMeta(BaseModel):
    """Model, provider, rubric prompt, and repeat-run provenance metadata."""

    judge_provider: str = "unknown"
    judge_model: str
    interviewer_provider: str = "unknown"
    interviewer_model: str = "unknown"
    prompt_version: str
    judge_runs: int
    coach_prompt_version: str = "coach-v1"
    used_mock: bool = False


class ReportPayload(BaseModel):
    """Complete JSON evaluation report returned by GET /api/v1/interviews/{id}/report."""

    interview_id: str
    role: str
    role_title: str
    level: str
    generated_at: datetime
    mode: str
    overall: ReportOverall
    dimensions: ReportDimensions
    questions: list[ReportQuestionBlock]
    delivery: Optional[ReportDelivery] = None
    skills: ReportSkills
    strengths: list[str]
    gaps: list[str]
    action_plan: list[ActionItem]
    disclaimer: str = "Practice feedback only. Not a hiring decision."
    confidence_note: str = (
        "Delivery confidence is a deterministic proxy derived from speaking pace, pauses, fillers, and hedges."
    )
    mock_warning: Optional[str] = None
    meta: ReportMeta


class ReportPendingResponse(BaseModel):
    """HTTP 202 response while background scoring and report generation finish."""

    interview_id: str
    status: str
    message: str = "Report generation is still in progress. Poll again shortly."
