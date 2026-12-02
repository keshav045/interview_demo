"""Verify V4 provider routing and useful failure behavior without sending candidate data."""

import json
import tempfile
from pathlib import Path

import pytest
import respx
from fastapi.testclient import TestClient

from app.config import GROQ_BASE_URL, OPENROUTER_BASE_URL, Settings
from app.llm.base import LLMUnavailableError
from app.llm.online import check_online_models
from app.llm.router import build_llm_router
from app.main import create_app


def online_settings(**overrides) -> Settings:
    return Settings(**{
        "_env_file": None,
        "storage_dir": tempfile.mkdtemp(prefix="online-test-quota-"),
        "llm_mode": "online",
        "privacy_mode": "cloud",
        "groq_api_key": "test-groq-key",
        "groq_free_tier_confirmed": True,
        **overrides,
    })


@pytest.mark.parametrize(
    "invalid",
    [
        {"privacy_mode": "local"},
        {"groq_free_tier_confirmed": False},
        {"groq_api_key": ""},
        {"allow_mock_fallback": True},
        {"llm_fallback_provider": "ollama"},
        {"backup_model": "vendor/model", "openrouter_api_key": "test-router-key"},
        {"backup_model": "openrouter/free", "openrouter_api_key": "test-router-key"},
        {"backup_model": "vendor/model:free"},
        {"enable_topic_coverage": True},
    ],
)
def test_online_rejects_unsafe_configuration(invalid: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        build_llm_router(online_settings(**invalid))


def test_paid_mode_is_rejected_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALLOW_PAID_MODELS", "true")
    with pytest.raises(ValueError, match="ALLOW_PAID_MODELS must be false"):
        online_settings()


@respx.mock
@pytest.mark.parametrize(
    ("role", "model"),
    [
        ("interviewer", "qwen/qwen3.8-27b"),
        ("judge", "openai/gpt-oss-120b"),
        ("fast", "openai/gpt-oss-20b"),
    ],
)
def test_online_pins_models_and_sends_schema(role: str, model: str) -> None:
    cfg = online_settings(llm_base_url="http://localhost:11434", llm_model_judge="arbitrary-model")
    route = respx.post(f"{GROQ_BASE_URL}/chat/completions").respond(
        200,
        json={
            "model": model,
            "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 49},
        },
    )
    schema = {"type": "object"}
    result = build_llm_router(cfg, role=role).generate([], json_schema=schema)
    assert route.calls.last.request.headers["Authorization"] == "Bearer test-groq-key"
    payload = json.loads(route.calls.last.request.content)
    assert payload["model"] == model
    assert payload["service_tier"] == "on_demand"
    assert payload["reasoning_effort"] == ("none" if role == "interviewer" else "low")
    assert payload["response_format"]["json_schema"]["schema"] == schema
    assert (result.provider, result.model, result.usage["total_tokens"], result.finish_reason) == (
        "groq", model, 49, "stop",
    )


@respx.mock
def test_online_429_honors_cooldown_and_only_interviewer_can_use_free_backup() -> None:
    cfg = online_settings(
        groq_api_key="test-groq-cooldown", backup_model="vendor/model:free",
        openrouter_api_key="test-router-key",
    )
    primary = respx.post(f"{GROQ_BASE_URL}/chat/completions").respond(
        429, headers={"Retry-After": "3600"},
    )
    fallback = respx.post(f"{OPENROUTER_BASE_URL}/chat/completions").respond(
        200, json={"choices": [{"message": {"content": "Next question?"}}]},
    )
    for _ in range(2):
        result = build_llm_router(cfg).generate([])
        assert (result.provider, result.model) == ("openrouter", "vendor/model:free")
    assert primary.call_count == 1
    payload = json.loads(fallback.calls.last.request.content)
    assert payload["model"] == "vendor/model:free"
    assert payload["provider"]["max_price"] == {"prompt": 0, "completion": 0, "request": 0}

    for role in ("judge", "fast"):
        with pytest.raises(LLMUnavailableError, match="quota exhausted"):
            build_llm_router(cfg, role=role).generate([])
    assert primary.call_count == 3
    assert fallback.call_count == 2


@respx.mock
def test_online_model_discovery_reports_missing_models() -> None:
    route = respx.get(f"{GROQ_BASE_URL}/models").respond(
        200, json={"data": [{"id": "openai/gpt-oss-20b"}, {"id": "qwen/qwen3.8-27b"}]},
    )
    with pytest.raises(LLMUnavailableError, match="Missing Groq models: openai/gpt-oss-120b"):
        check_online_models(online_settings())
    assert route.called


@respx.mock
def test_online_resume_route_reports_provider_quota_and_removes_failed_upload(tmp_path: Path) -> None:
    cfg = online_settings(
        groq_api_key="test-groq-resume-route",
        database_url=f"sqlite:///{(tmp_path / 'online.db').as_posix()}",
        storage_dir=str(tmp_path / "storage"),
    )
    respx.get(f"{GROQ_BASE_URL}/models").respond(
        200,
        json={"data": [{"id": cfg.resolve_role_model(role)} for role in ("fast", "judge", "interviewer")]},
    )
    completion = respx.post(f"{GROQ_BASE_URL}/chat/completions").respond(
        429, headers={"Retry-After": "60"},
    )
    sample = Path(__file__).resolve().parents[2] / "evals/resume_eval/samples/01_genai_standard.pdf"
    with TestClient(create_app(cfg)) as client:
        assert client.get("/readyz").json()["llm_provider"] == "groq"
        guest = client.post("/api/v1/auth/guest")
        assert guest.status_code == 201
        response = client.post(
            "/api/v1/resumes",
            headers={"Authorization": f"Bearer {guest.json()['access_token']}"},
            data={"cloud_consent": "true"},
            files={"file": ("sample.pdf", sample.read_bytes(), "application/pdf")},
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "LLM_UNAVAILABLE"
    assert completion.call_count == 1
    assert json.loads(completion.calls.last.request.content)["model"] == "openai/gpt-oss-20b"
    assert not list((tmp_path / "storage" / "uploads").iterdir())


@respx.mock
def test_cloud_resume_upload_requires_consent_before_reading_file(tmp_path: Path) -> None:
    cfg = online_settings(
        database_url=f"sqlite:///{(tmp_path / 'consent.db').as_posix()}",
        storage_dir=str(tmp_path / "storage"),
    )
    respx.get(f"{GROQ_BASE_URL}/models").respond(
        200,
        json={
            "data": [
                {"id": "openai/gpt-oss-20b"},
                {"id": "openai/gpt-oss-120b"},
                {"id": "qwen/qwen3.8-27b"},
            ]
        },
    )
    with TestClient(create_app(cfg)) as client:
        guest = client.post("/api/v1/auth/guest")
        response = client.post(
            "/api/v1/resumes",
            headers={"Authorization": f"Bearer {guest.json()['access_token']}"},
            files={"file": ("resume.pdf", b"not-read", "application/pdf")},
        )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "CLOUD_CONSENT_REQUIRED"
    assert not (tmp_path / "storage").exists()
