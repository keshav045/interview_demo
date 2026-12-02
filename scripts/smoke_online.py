"""Run a small live InterviewX text flow against the configured online providers."""

import io
import json
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps" / "api"))

from app.config import Settings  # noqa: E402
from app.db.session import create_db_engine  # noqa: E402
from app.main import create_app  # noqa: E402


def require_success(response, step: str) -> dict:
    """Return a JSON response or raise with the API's safe error envelope."""
    if not response.is_success:
        raise RuntimeError(f"{step} failed with HTTP {response.status_code}: {response.text}")
    return response.json()


def build_anonymous_resume() -> bytes:
    """Create a synthetic resume with technical facts and no personal identifiers."""
    output = io.BytesIO()
    document = canvas.Canvas(output, pagesize=letter)
    lines = [
        "Anonymous synthetic test profile",
        "Target role: GenAI Engineer",
        "Skills: Python, FastAPI, SQL, Docker, pgvector, retrieval augmented generation",
        "Project: Built a tenant-filtered retrieval service and measured recall and p95 latency.",
        "Experience: Two years building backend APIs, evaluation pipelines, and monitoring.",
        "Education: Computer science degree.",
    ]
    y_position = 750
    for line in lines:
        document.drawString(50, y_position, line)
        y_position -= 22
    document.showPage()
    document.save()
    return output.getvalue()


@contextmanager
def managed_app(settings: Settings) -> Iterator[FastAPI]:
    """Dispose the cached SQLAlchemy engine before deleting smoke-test artifacts."""
    engine = create_db_engine(settings)
    try:
        yield create_app(settings)
    finally:
        engine.dispose()


def run_smoke(temp_path: Path) -> None:
    """Verify live resume extraction, planning, judging, report JSON, and PDF."""
    settings = Settings(
        _env_file=ROOT / ".env",
        database_url=f"sqlite:///{(temp_path / 'smoke.db').as_posix()}",
        storage_dir=str(temp_path / "artifacts"),
        judge_runs=1,
        show_live_feedback=True,
    )
    settings.validate_online_llm()

    with managed_app(settings) as app, TestClient(app) as client:
        ready = require_success(client.get("/readyz"), "readiness")
        guest = require_success(client.post("/api/v1/auth/guest"), "guest login")
        headers = {"Authorization": f"Bearer {guest['access_token']}"}

        resume = require_success(
            client.post(
                "/api/v1/resumes",
                headers=headers,
                    data={"cloud_consent": "true"},
                files={
                    "file": (
                        "anonymous_synthetic_resume.pdf",
                        build_anonymous_resume(),
                        "application/pdf",
                    )
                },
            ),
            "resume upload",
        )

        interview = require_success(
            client.post(
                "/api/v1/interviews",
                headers=headers,
                json={
                    "resume_id": resume["resume_id"],
                    "role": "genai_engineer",
                    "level": "junior",
                    "mode": "text",
                    "num_questions": 3,
                },
            ),
            "interview creation",
        )
        interview_id = interview["interview_id"]
        answer = require_success(
            client.post(
                f"/api/v1/interviews/{interview_id}/answers",
                headers=headers,
                json={
                    "question_id": interview["question"]["id"],
                    "text": (
                        "I would define measurable quality and latency targets, build a tenant-filtered "
                        "evaluation set, compare retrieval approaches, test failure cases, and instrument "
                        "the production path before rollout."
                    ),
                    "duration_s": 35,
                },
            ),
            "answer submission",
        )
        require_success(
            client.post(f"/api/v1/interviews/{interview_id}/finish", headers=headers),
            "early finish",
        )

        report_response = None
        for _ in range(120):
            report_response = client.get(
                f"/api/v1/interviews/{interview_id}/report", headers=headers
            )
            if report_response.status_code != 202:
                break
            time.sleep(1)
        assert report_response is not None
        report = require_success(report_response, "report generation")

        if report["meta"]["used_mock"]:
            raise RuntimeError("Live smoke report unexpectedly contains mock output")
        if report["meta"]["judge_provider"] != "groq":
            raise RuntimeError("Live smoke report did not record Groq judge provenance")
        if not report["questions"]:
            raise RuntimeError("Live smoke report contains no evaluated questions")

        pdf = client.get(f"/api/v1/interviews/{interview_id}/report.pdf", headers=headers)
        if not pdf.is_success or not pdf.content.startswith(b"%PDF-"):
            raise RuntimeError(f"PDF report failed with HTTP {pdf.status_code}")

        metrics = require_success(client.get("/api/v1/dev/metrics"), "dev metrics")
        if metrics["stages"]["judge"]["count"] < 1:
            raise RuntimeError("Live smoke did not record synchronous judge timing")
        summary = {
            "ready": ready["status"],
            "provider": ready["llm_provider"],
            "resume_skills": len(resume["profile"]["skills"]),
            "planned_questions": interview["progress"]["total"],
            "answer_done": answer["done"],
            "overall_score": report["overall"]["interview_score"],
            "judge_model": report["meta"]["judge_model"],
            "interviewer_model": report["meta"]["interviewer_model"],
            "used_mock": report["meta"]["used_mock"],
            "pdf_bytes": len(pdf.content),
            "stage_metrics": metrics["stages"],
        }
        print(json.dumps(summary, indent=2, sort_keys=True))


def main() -> int:
    """Run the smoke flow in a child process so Windows can clean up SQLite afterward."""
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        run_smoke(Path(sys.argv[2]))
        return 0
    with tempfile.TemporaryDirectory(prefix="interviewx-online-smoke-") as temp_dir:
        result = subprocess.run(  # noqa: S603
            [sys.executable, str(Path(__file__).resolve()), "--worker", temp_dir],
            check=False,
        )
        return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
