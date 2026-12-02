"""Tests for Render hosted readiness, multi-provider online routing, retention cron, and PII redaction."""

import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import respx
from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from app.config import GEMINI_BASE_URL, NVIDIA_BASE_URL, OPENROUTER_BASE_URL, Settings
from app.db.models import EvaluationJob, Interview, Resume, User
from app.db.session import create_db_engine, create_session_factory
from app.llm.base import LLMUnavailableError
from app.llm.online import check_online_models
from app.llm.router import build_llm_router
from app.main import create_app
from app.services.job_worker import recover_interrupted_jobs


def _pdf_with_pii() -> bytes:
    buf = io.BytesIO()
    doc = canvas.Canvas(buf, pagesize=letter)
    lines = [
        "Jordan Candidate",
        "Email: secret.candidate@example.org",
        "Phone: +1 555-867-5309",
        "Portfolio: https://jordan-portfolio.example.com/projects",
        "Skills: Python, FastAPI, PostgreSQL, Docker",
        "Project: Built retrieval API with pgvector and latency dashboards.",
        "Experience: Backend Engineer (2024 - 2026): Reduced API tail latency.",
        "Education: B.Tech Computer Science",
    ]
    y = 750
    for line in lines:
        doc.drawString(50, y, line)
        y -= 20
    doc.showPage()
    doc.save()
    return buf.getvalue()


def test_postgres_url_and_cors_bare_render_host_normalization() -> None:
    cfg = Settings(
        _env_file=None,
        env="prod",
        database_url="postgres://user:pass@ep-cool-host.us-east-2.aws.neon.tech/interviewx",
        cors_origins="interviewx-web.onrender.com, https://custom.example.com/",
        jwt_secret="x" * 32,
        llm_mode="online",
        online_provider="gemini",
        privacy_mode="cloud",
        gemini_api_key="test-gemini-key",
    )
    assert cfg.database_url.startswith("postgresql://")
    assert cfg.cors_origins_list == [
        "https://interviewx-web.onrender.com",
        "https://custom.example.com",
    ]
    assert cfg.effective_stt_provider == "browser"
    cfg.validate_runtime()


@respx.mock
def test_gemini_online_routing_models_prefix_and_stt_browser_fallback(tmp_path: Path) -> None:
    cfg = Settings(
        _env_file=None,
        database_url=f"sqlite:///{(tmp_path / 'gemini.db').as_posix()}",
        storage_dir=str(tmp_path / "storage"),
        llm_mode="online",
        online_provider="gemini",
        privacy_mode="cloud",
        gemini_api_key="test-gemini-key",
        ephemeral_storage=True,
    )
    respx.get(f"{GEMINI_BASE_URL}/models").respond(
        200,
        json={
            "data": [
                {"id": "models/gemini-2.5-flash"},
                {"id": "models/gemini-2.5-flash-lite"},
            ]
        },
    )
    check_online_models(cfg)

    chat = respx.post(f"{GEMINI_BASE_URL}/chat/completions").respond(
        200,
        json={
            "model": "gemini-2.5-flash-lite",
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "skills": ["Python", "FastAPI", "PostgreSQL", "Docker"],
                                "projects": [
                                    {
                                        "name": "Retrieval API",
                                        "tech": ["pgvector", "FastAPI"],
                                        "impact": "latency dashboards",
                                    }
                                ],
                                "experience": [],
                                "education": ["B.Tech Computer Science"],
                                "certifications": [],
                                "parse_confidence": 0.9,
                            }
                        )
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 120, "completion_tokens": 60, "total_tokens": 180},
        },
    )

    with TestClient(create_app(cfg)) as client:
        ready = client.get("/readyz")
        assert ready.status_code == 200
        assert ready.json()["llm_provider"] == "gemini"

        privacy = client.get("/api/v1/meta/privacy").json()
        assert privacy["livekit_enabled"] is False
        assert privacy["stt_provider"] == "browser"
        assert "gemini" in privacy["cloud_transfer_summary"].lower()

        guest = client.post("/api/v1/auth/guest").json()
        headers = {"Authorization": f"Bearer {guest['access_token']}"}
        up = client.post(
            "/api/v1/resumes",
            headers=headers,
            data={"cloud_consent": "true"},
            files={"file": ("pii_resume.pdf", _pdf_with_pii(), "application/pdf")},
        )
        assert up.status_code == 201
        rid = up.json()["resume_id"]

        # Verify PII was redacted before outgoing cloud LLM request.
        sent_body = chat.calls.last.request.content.decode("utf-8")
        assert "secret.candidate@example.org" not in sent_body
        assert "867-5309" not in sent_body
        assert "jordan-portfolio.example.com" not in sent_body

        # Ephemeral storage deletes uploaded PDF after extraction, and delete succeeds cleanly.
        assert not list((tmp_path / "storage" / "uploads").glob("*.pdf"))
        assert client.delete(f"/api/v1/resumes/{rid}", headers=headers).status_code == 200


@respx.mock
def test_openrouter_and_nvidia_validation_and_generation() -> None:
    or_cfg = Settings(
        _env_file=None,
        llm_mode="online",
        online_provider="openrouter",
        privacy_mode="cloud",
        openrouter_api_key="test-or-key",
        online_model_judge="nvidia/nemotron-3.5-super-vl:free",
    )
    route = respx.post(f"{OPENROUTER_BASE_URL}/chat/completions").respond(
        200,
        json={"choices": [{"message": {"content": "{}"}}]},
    )
    res = build_llm_router(or_cfg, role="judge").generate([], json_schema={"type": "object"})
    payload = json.loads(route.calls.last.request.content)
    assert payload["model"] == "nvidia/nemotron-3.5-super-vl:free"
    assert payload["provider"]["max_price"] == {"prompt": 0, "completion": 0, "request": 0}
    assert res.provider == "openrouter"

    bad_or = or_cfg.model_copy(update={"online_model_judge": "openai/gpt-4o"})
    with pytest.raises(ValueError, match="openrouter/free"):
        bad_or.validate_online_llm()

    respx.get(f"{OPENROUTER_BASE_URL}/models").respond(200, json={"data": []})
    with pytest.raises(LLMUnavailableError, match="Missing OpenRouter models"):
        check_online_models(or_cfg)

    nv_cfg = Settings(
        _env_file=None,
        llm_mode="online",
        online_provider="nvidia",
        privacy_mode="cloud",
        nvidia_api_key="test-nv-key",
        deepgram_api_key="test-dg-key",
    )
    assert nv_cfg.effective_stt_provider == "deepgram"
    nv_route = respx.post(f"{NVIDIA_BASE_URL}/chat/completions").respond(
        200,
        json={"choices": [{"message": {"content": "{}"}}]},
    )
    nv_res = build_llm_router(nv_cfg, role="judge").generate([], json_schema={"type": "object"})
    nv_payload = json.loads(nv_route.calls.last.request.content)
    assert nv_payload["model"] == "meta/llama-3.3-70b-instruct"
    assert nv_payload["response_format"]["type"] == "json_schema"
    assert nv_res.provider == "nvidia"


def test_retention_cron_endpoint_and_browser_stt_route(tmp_path: Path) -> None:
    cfg = Settings(
        _env_file=None,
        database_url=f"sqlite:///{(tmp_path / 'ops.db').as_posix()}",
        storage_dir=str(tmp_path / "storage"),
        llm_provider="mock",
        stt_provider="browser",
        retention_cron_token="super-secret-retention-token",
    )
    with TestClient(create_app(cfg)) as client:
        assert client.post("/api/v1/ops/retention").status_code == 403
        assert (
            client.post("/api/v1/ops/retention", headers={"X-Retention-Token": "wrong"}).status_code
            == 403
        )
        ok = client.post(
            "/api/v1/ops/retention",
            headers={"X-Retention-Token": "super-secret-retention-token"},
        )
        assert ok.status_code == 200
        assert ok.json()["deleted_resumes"] == 0

        guest = client.post("/api/v1/auth/guest").json()
        headers = {"Authorization": f"Bearer {guest['access_token']}"}
        up = client.post(
            "/api/v1/resumes",
            headers=headers,
            files={"file": ("resume.pdf", _pdf_with_pii(), "application/pdf")},
        ).json()
        iv = client.post(
            "/api/v1/interviews",
            headers=headers,
            json={"resume_id": up["resume_id"], "role": "genai_engineer", "level": "junior", "mode": "voice", "num_questions": 3},
        ).json()
        audio_res = client.post(
            f"/api/v1/interviews/{iv['interview_id']}/audio",
            headers=headers,
            data={"question_id": iv["question"]["id"], "keep_audio": "false"},
            files={"file": ("ans.webm", b"\x1a\x45\xdf\xa3dummy", "audio/webm")},
        )
        assert audio_res.status_code == 200
        assert audio_res.json()["fallback_to_text"] is True
        assert audio_res.json()["stt_engine"] == "browser-speech"


@respx.mock
def test_deepgram_question_tts_endpoint_and_privacy_disclosure(tmp_path: Path) -> None:
    cfg = Settings(
        _env_file=None,
        database_url=f"sqlite:///{(tmp_path / 'dg.db').as_posix()}",
        storage_dir=str(tmp_path / "storage"),
        llm_provider="mock",
        privacy_mode="cloud",
        stt_provider="deepgram",
        tts_engine="deepgram",
        deepgram_api_key="dg-test-key",
    )
    respx.post("https://api.deepgram.com/v1/speak").respond(200, content=b"RIFF" + b"\0" * 100)
    with TestClient(create_app(cfg)) as client:
        priv = client.get("/api/v1/meta/privacy").json()
        assert priv["stt_provider"] == "deepgram"
        assert priv["tts_engine"] == "deepgram"
        assert "deepgram" in priv["cloud_transfer_summary"].lower()

        guest = client.post("/api/v1/auth/guest").json()
        headers = {"Authorization": f"Bearer {guest['access_token']}"}
        up = client.post(
            "/api/v1/resumes",
            headers=headers,
            data={"cloud_consent": "true"},
            files={"file": ("resume.pdf", _pdf_with_pii(), "application/pdf")},
        ).json()
        iv = client.post(
            "/api/v1/interviews",
            headers=headers,
            json={"resume_id": up["resume_id"], "role": "genai_engineer", "level": "junior", "mode": "voice", "num_questions": 3},
        ).json()
        tts_res = client.get(
            f"/api/v1/interviews/{iv['interview_id']}/questions/{iv['question']['id']}/audio",
            headers=headers,
        )
        assert tts_res.status_code == 200
        assert tts_res.headers["X-TTS-Engine"] == "deepgram"
        assert tts_res.content.startswith(b"RIFF")


def test_recover_interrupted_jobs_rescues_stale_running_and_scoring(tmp_path: Path) -> None:
    cfg = Settings(
        _env_file=None,
        database_url=f"sqlite:///{(tmp_path / 'recover.db').as_posix()}",
        storage_dir=str(tmp_path / "storage"),
        llm_provider="mock",
    )
    engine = create_db_engine(cfg)
    from app.db.session import init_db

    init_db(cfg)
    factory = create_session_factory(engine)
    now = datetime.now(timezone.utc)
    with factory() as db:
        u = User(email="recover@example.com", password_hash="test-hash", is_guest=False)
        db.add(u)
        db.flush()
        res = Resume(
            user_id=u.id,
            filename="r.pdf",
            file_path="",
            raw_text_hash="h",
            cleaned_text="Python FastAPI SQL Docker",
            profile_json={"skills": ["Python"]},
            parse_confidence=0.8,
            delete_after=now + timedelta(days=30),
        )
        db.add(res)
        db.flush()
        iv1 = Interview(user_id=u.id, resume_id=res.id, role="genai_engineer", level="junior", mode="text", status="scoring")
        iv2 = Interview(user_id=u.id, resume_id=res.id, role="genai_engineer", level="junior", mode="text", status="scoring")
        db.add_all([iv1, iv2])
        db.flush()
        db.add(
            EvaluationJob(
                interview_id=iv1.id,
                kind="evaluate",
                status="running",
                idempotency_key="stale-1",
                payload_json={"done": True},
                attempts=1,
                max_attempts=3,
                locked_at=now - timedelta(seconds=120),
                available_at=now - timedelta(seconds=120),
            )
        )
        db.add(
            EvaluationJob(
                interview_id=iv2.id,
                kind="evaluate",
                status="running",
                idempotency_key="stale-2",
                payload_json={"done": True},
                attempts=3,
                max_attempts=3,
                locked_at=now - timedelta(seconds=120),
                available_at=now - timedelta(seconds=120),
            )
        )
        db.commit()
        iv1_id, iv2_id = iv1.id, iv2.id

    recover_interrupted_jobs(cfg, stale_after_seconds=60)
    with factory() as db:
        jobs = {j.idempotency_key: j for j in db.query(EvaluationJob).all()}
        assert jobs["stale-1"].status == "queued"
        assert jobs["stale-1"].locked_at is None
        assert jobs["stale-2"].status == "failed"
        assert db.get(Interview, iv2_id).status == "failed"  # type: ignore[union-attr]
        assert db.get(Interview, iv1_id).status == "scoring"  # type: ignore[union-attr]
