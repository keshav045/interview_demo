"""Pydantic schemas for question planning, interview state machine, and history."""

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field


class QuestionPlanItem(BaseModel):
    """Single planned interview question (Appendix A)."""

    type: Literal["resume", "technical", "behavioral", "situational"]
    text: str = Field(min_length=10, max_length=300)
    competency: str
    difficulty: Literal["easy", "medium", "hard"]
    resume_ref: Optional[str] = None


class QuestionPlanBatch(BaseModel):
    """Wrapper schema for structured LLM question plan generation."""

    questions: list[QuestionPlanItem]


class InterviewCreateRequest(BaseModel):
    """Request body for POST /api/v1/interviews."""

    resume_id: str
    role: str = Field(default="genai_engineer", min_length=2, max_length=64)
    level: Literal["junior", "mid", "senior"] = "junior"
    jd_text: Optional[str] = Field(default=None, max_length=6000)
    mode: Literal["text", "voice"] = "text"
    num_questions: int = Field(default=8, ge=3, le=12)


class InterviewProgress(BaseModel):
    """Question progress counters."""

    asked: int
    total: int


class QuestionOut(BaseModel):
    """Question object returned to the candidate UI."""

    id: str
    idx: int
    type: str
    text: str
    competency: str
    difficulty: str
    resume_ref: Optional[str] = None


class InterviewCreateResponse(BaseModel):
    """Response body for POST /api/v1/interviews (Section 7.1)."""

    interview_id: str
    status: str
    progress: InterviewProgress
    question: QuestionOut


class LiveFeedback(BaseModel):
    """Optional immediate answer score shown only when SHOW_LIVE_FEEDBACK=true."""

    clarity: int
    depth: int
    relevance: int
    strengths: list[str] = []
    weaknesses: list[str] = []


class AnswerSubmitRequest(BaseModel):
    """Request body for POST /api/v1/interviews/{id}/answers (Section 7.2)."""

    question_id: str
    text: str = Field(..., min_length=1, max_length=2000)
    duration_s: Optional[float] = Field(default=None, ge=0.0, le=300.0)


class AnswerSubmitResponse(BaseModel):
    """Response body for POST /api/v1/interviews/{id}/answers."""

    done: bool
    next_question: Optional[QuestionOut] = None
    progress: InterviewProgress
    feedback: Optional[LiveFeedback] = None


class InterviewFinishResponse(BaseModel):
    """Response body for POST /api/v1/interviews/{id}/finish."""

    interview_id: str
    status: str


class InterviewStatusResponse(BaseModel):
    """Response body for GET /api/v1/interviews/{id}."""

    interview_id: str
    role: str
    level: str
    mode: str
    status: str
    progress: InterviewProgress
    current_question: Optional[QuestionOut] = None
    preparation_message: str | None = None
    questions: list[QuestionOut] = []
    started_at: datetime
    ended_at: Optional[datetime] = None


class InterviewHistoryItem(BaseModel):
    """Single row in GET /api/v1/interviews paginated history."""

    interview_id: str
    role: str
    level: str
    mode: str
    status: str
    overall_score: Optional[float] = None
    started_at: datetime
    ended_at: Optional[datetime] = None


class InterviewHistoryResponse(BaseModel):
    """Paginated list of past interviews."""

    items: list[InterviewHistoryItem]
    total: int
    page: int
    page_size: int
