"""Health and readiness probes (/healthz, /readyz)."""

from fastapi import APIRouter, Depends

from app.config import Settings
from app.core.errors import AppError
from app.db.session import check_database_ready
from app.deps import get_app_settings
from app.llm.base import LLMError
from app.llm.ollama import check_ollama_models
from app.llm.online import check_online_models
from app.schemas.common import HealthResponse, ReadyResponse

router = APIRouter(tags=["health"])


def _check_llm_provider_ready(settings: Settings) -> str:
    """Verify configured LLM providers for privacy compliance, reachability, and pulled models."""
    settings.validate_llm_privacy()
    if settings.llm_mode == "online":
        check_online_models(settings)
        return settings.online_provider

    interviewer_prov = settings.resolve_role_provider("interviewer")
    judge_prov = settings.resolve_role_provider("judge")

    for role, prov in (("interviewer", interviewer_prov), ("judge", judge_prov)):
        if prov == "mock":
            continue
        if prov == "openai_compat":
            if not settings.resolve_role_base_url(role):
                raise ValueError(f"LLM_BASE_URL is required for {role} openai_compat provider")
            continue
        if prov != "ollama":
            raise ValueError(f"Unsupported LLM provider for {role}: {prov}")

    ollama_checks: dict[str, list[str]] = {}
    for role, prov in (("interviewer", interviewer_prov), ("judge", judge_prov)):
        if prov == "ollama":
            base_url = settings.resolve_role_base_url(role)
            model = settings.resolve_role_model(role)
            ollama_checks.setdefault(base_url, [])
            if model and model not in ollama_checks[base_url]:
                ollama_checks[base_url].append(model)

    if (
        settings.llm_fallback_model.strip()
        and (
            settings.llm_fallback_provider == "ollama"
            or (not settings.llm_fallback_provider and interviewer_prov == "ollama")
        )
    ):
        fb_url = settings.resolve_role_base_url("interviewer")
        ollama_checks.setdefault(fb_url, []).append(settings.llm_fallback_model.strip())

    for base_url, models in ollama_checks.items():
        check_ollama_models(base_url, models)

    return interviewer_prov


@router.get("/healthz", response_model=HealthResponse)
def healthz(settings: Settings = Depends(get_app_settings)) -> HealthResponse:
    """Return service liveness status."""
    return HealthResponse(status="ok", env=settings.env, version="1.0.0")


@router.get("/readyz", response_model=ReadyResponse)
def readyz(settings: Settings = Depends(get_app_settings)) -> ReadyResponse:
    """Verify database connectivity and configured LLM availability."""
    try:
        check_database_ready(settings)
    except Exception as exc:
        raise AppError(503, "DB_NOT_READY", "Database connection failed") from exc

    try:
        provider_status = _check_llm_provider_ready(settings)
    except (ValueError, LLMError) as exc:
        msg = str(exc)
        code = "LLM_MODEL_MISSING" if msg.startswith("Missing ") else "LLM_UNAVAILABLE"
        raise AppError(503, code, msg) from exc

    return ReadyResponse(
        status="ready",
        database="ok",
        llm_provider=provider_status,
    )
