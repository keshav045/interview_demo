"""Add online quota accounting, durable jobs, consent, and transcript fields.

Revision ID: 0003_online_quota_jobs_consent
Revises: 0002_add_score_judge_provider
Create Date: 2026-12-02 02:00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003_online_quota_jobs_consent"
down_revision: str | Sequence[str] | None = "0002_add_score_judge_provider"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "resumes", sa.Column("cloud_consent_at", sa.DateTime(timezone=True), nullable=True)
    )
    op.add_column(
        "resumes", sa.Column("cloud_consent_provider", sa.String(length=64), nullable=True)
    )
    op.add_column("answers", sa.Column("raw_transcript", sa.Text(), nullable=True))
    op.add_column("answers", sa.Column("confirmed_transcript", sa.Text(), nullable=True))
    op.add_column("scores", sa.Column("correctness", sa.Float(), nullable=True))
    op.add_column("scores", sa.Column("concept_coverage", sa.Float(), nullable=True))
    op.add_column("scores", sa.Column("practical_understanding", sa.Float(), nullable=True))

    op.create_table(
        "provider_quota_buckets",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("provider", sa.String(length=32), nullable=False),
        sa.Column("model", sa.String(length=128), nullable=False),
        sa.Column("window_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("window_seconds", sa.Integer(), nullable=False),
        sa.Column("request_count", sa.Integer(), nullable=False),
        sa.Column("reserved_tokens", sa.Integer(), nullable=False),
        sa.Column("consumed_tokens", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "provider",
            "model",
            "window_start",
            "window_seconds",
            name="uq_provider_quota_window",
        ),
    )
    op.create_index(
        "ix_provider_quota_buckets_provider",
        "provider_quota_buckets",
        ["provider"],
        unique=False,
    )
    op.create_index(
        "ix_provider_quota_buckets_model",
        "provider_quota_buckets",
        ["model"],
        unique=False,
    )

    op.create_table(
        "provider_usage",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("idempotency_key", sa.String(length=128), nullable=False),
        sa.Column("provider", sa.String(length=32), nullable=False),
        sa.Column("model", sa.String(length=128), nullable=False),
        sa.Column("task", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("reserved_tokens", sa.Integer(), nullable=False),
        sa.Column("prompt_tokens", sa.Integer(), nullable=False),
        sa.Column("completion_tokens", sa.Integer(), nullable=False),
        sa.Column("total_tokens", sa.Integer(), nullable=False),
        sa.Column("finish_reason", sa.String(length=64), nullable=True),
        sa.Column("bucket_ids_json", sa.JSON(), nullable=False),
        sa.Column("requested_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("reset_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_provider_usage_idempotency_key",
        "provider_usage",
        ["idempotency_key"],
        unique=True,
    )
    op.create_index(
        "ix_provider_usage_provider", "provider_usage", ["provider"], unique=False
    )
    op.create_index("ix_provider_usage_model", "provider_usage", ["model"], unique=False)

    op.create_table(
        "evaluation_jobs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("interview_id", sa.String(length=36), nullable=True),
        sa.Column("kind", sa.String(length=48), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("idempotency_key", sa.String(length=128), nullable=False),
        sa.Column("payload_json", sa.JSON(), nullable=False),
        sa.Column("result_json", sa.JSON(), nullable=True),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("max_attempts", sa.Integer(), nullable=False),
        sa.Column("available_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("locked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_error_code", sa.String(length=64), nullable=True),
        sa.Column("last_error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["interview_id"], ["interviews.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_evaluation_jobs_interview_id",
        "evaluation_jobs",
        ["interview_id"],
        unique=False,
    )
    op.create_index("ix_evaluation_jobs_kind", "evaluation_jobs", ["kind"], unique=False)
    op.create_index("ix_evaluation_jobs_status", "evaluation_jobs", ["status"], unique=False)
    op.create_index(
        "ix_evaluation_jobs_idempotency_key",
        "evaluation_jobs",
        ["idempotency_key"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index("ix_evaluation_jobs_idempotency_key", table_name="evaluation_jobs")
    op.drop_index("ix_evaluation_jobs_status", table_name="evaluation_jobs")
    op.drop_index("ix_evaluation_jobs_kind", table_name="evaluation_jobs")
    op.drop_index("ix_evaluation_jobs_interview_id", table_name="evaluation_jobs")
    op.drop_table("evaluation_jobs")

    op.drop_index("ix_provider_usage_model", table_name="provider_usage")
    op.drop_index("ix_provider_usage_provider", table_name="provider_usage")
    op.drop_index("ix_provider_usage_idempotency_key", table_name="provider_usage")
    op.drop_table("provider_usage")

    op.drop_index("ix_provider_quota_buckets_model", table_name="provider_quota_buckets")
    op.drop_index("ix_provider_quota_buckets_provider", table_name="provider_quota_buckets")
    op.drop_table("provider_quota_buckets")

    op.drop_column("scores", "practical_understanding")
    op.drop_column("scores", "concept_coverage")
    op.drop_column("scores", "correctness")
    op.drop_column("answers", "confirmed_transcript")
    op.drop_column("answers", "raw_transcript")
    op.drop_column("resumes", "cloud_consent_provider")
    op.drop_column("resumes", "cloud_consent_at")
