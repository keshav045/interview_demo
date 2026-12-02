"""Typed InterviewX runtime configuration and production safety checks."""

import ipaddress
import re
from functools import lru_cache
from typing import Literal
from urllib.parse import urlparse

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_DEFAULT_PLACEHOLDER_SECRETS = {
    "",
    "none",
    "secret",
    "change-me",
    "change-me-with-at-least-32-random-characters",
}

_SINGLE_LABEL_HOST_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}$")
_VALID_PROVIDERS = {"mock", "ollama", "openai_compat"}
ONLINE_ROLES = ("interviewer", "judge", "fast")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
ONLINE_PROVIDER_BASE_URLS = {
    "groq": GROQ_BASE_URL,
    "openrouter": OPENROUTER_BASE_URL,
    "gemini": GEMINI_BASE_URL,
    "nvidia": NVIDIA_BASE_URL,
}
DEFAULT_ONLINE_MODELS: dict[str, dict[str, str]] = {
    "groq": {
        "interviewer": "qwen/qwen3.8-27b",
        "judge": "openai/gpt-oss-120b",
        "fast": "openai/gpt-oss-20b",
    },
    "gemini": {
        "interviewer": "gemini-2.5-flash-lite",
        "judge": "gemini-2.5-flash",
        "fast": "gemini-2.5-flash-lite",
    },
    "openrouter": {
        "interviewer": "openrouter/free",
        "judge": "openrouter/free",
        "fast": "openrouter/free",
    },
    "nvidia": {
        "interviewer": "meta/llama-3.1-8b-instruct",
        "judge": "meta/llama-3.3-70b-instruct",
        "fast": "meta/llama-3.1-8b-instruct",
    },
}
_ONLINE_MODELS = DEFAULT_ONLINE_MODELS["groq"]
_FREE_OPENROUTER_MODEL = re.compile(r"[a-z0-9][a-z0-9_.-]*/[a-z0-9][a-z0-9_.-]*:free", re.I)


def normalize_database_url(url: str) -> str:
    """Normalize postgres:// URLs from PaaS providers to SQLAlchemy 2.x postgresql://."""
    raw = str(url).strip()
    if raw.startswith("postgres://"):
        return "postgresql://" + raw[len("postgres://") :]
    return raw


def is_safe_local_or_private_host(host: str) -> bool:
    """Return True only for loopback, Docker internal service names, .local/.internal, or private IPs."""
    clean = host.strip().lower().strip("[]")
    if not clean or "*" in clean or any(ch.isspace() for ch in clean):
        return False
    if clean in {"localhost", "host.docker.internal"}:
        return True
    try:
        ip = ipaddress.ip_address(clean)
        return not ip.is_unspecified and (ip.is_loopback or ip.is_private)
    except ValueError:
        pass
    if clean.endswith((".local", ".internal", ".localhost")):
        return True
    # Single-label Docker Compose service hostname (e.g. 'ollama'), never public FQDN
    return "." not in clean and bool(_SINGLE_LABEL_HOST_RE.match(clean))


def parse_local_llm_hosts(hosts_csv: str) -> set[str]:
    """Parse LOCAL_LLM_HOSTS and reject any public internet hostname."""
    allowed: set[str] = set()
    for raw in hosts_csv.split(","):
        clean = raw.strip().lower().strip("[]")
        if not clean:
            continue
        if not is_safe_local_or_private_host(clean):
            raise ValueError(
                f"LOCAL_LLM_HOSTS rejects public or unsafe host '{raw.strip()}'; "
                "only loopback, private IPs, and internal service names are permitted."
            )
        allowed.add(clean)
    return allowed


def is_allowed_local_llm_url(url: str, local_hosts_csv: str = "localhost,127.0.0.1,::1") -> bool:
    """Return True if URL points to a host in the validated LOCAL_LLM_HOSTS allow-list."""
    if not url:
        return False
    parsed = urlparse(url)
    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    host = (parsed.hostname or "").strip().lower().strip("[]")
    if not host:
        return False
    allowed_hosts = parse_local_llm_hosts(local_hosts_csv)
    return host in allowed_hosts and is_safe_local_or_private_host(host)


def is_localhost_url(url: str) -> bool:
    """Return True if the URL host points to local loopback only."""
    return is_allowed_local_llm_url(url, "localhost,127.0.0.1,::1")


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Literal["dev", "prod"] = "dev"
    database_url: str = "sqlite:///./interviewx.db"

    llm_mode: Literal["legacy", "online"] = "legacy"
    online_provider: Literal["groq", "gemini", "openrouter", "nvidia"] = "groq"
    allow_paid_models: Literal[False] = False
    groq_api_key: str = ""
    groq_free_tier_confirmed: bool = False
    gemini_api_key: str = ""
    nvidia_api_key: str = ""
    openrouter_api_key: str = ""
    backup_model: str = ""
    online_model_interviewer: str = ""
    online_model_judge: str = ""
    online_model_fast: str = ""
    online_judge_max_tokens: int = 1200
    online_rag_max_chars: int = 2400

    llm_provider: Literal["mock", "ollama", "openai_compat"] = "mock"
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model_interviewer: str = ""
    llm_timeout_interviewer_s: float = 30.0

    llm_provider_judge: str = ""
    llm_base_url_judge: str = ""
    llm_api_key_judge: str = ""
    llm_model_judge: str = ""
    llm_timeout_judge_s: float = 90.0

    allow_mock_fallback: bool = False
    llm_fallback_provider: str = ""
    llm_fallback_model: str = ""

    ollama_num_ctx: int = 4096
    ollama_keep_alive: str = "30m"

    privacy_mode: Literal["local", "cloud"] = "local"
    local_llm_hosts: str = "localhost,127.0.0.1,::1"
    judge_runs: int = 2
    judge_temperature: float = 0.0
    judge_use_anchors: bool = False
    judge_per_dimension: bool = False
    judge_use_json_schema: bool = True
    enable_topic_coverage: bool = False
    ollama_embed_model: str = "nomic-embed-text"
    topic_coverage_threshold: float = 0.45
    show_live_feedback: bool = False

    cors_origins: str = ""
    jwt_secret: str = ""
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60

    rate_limit_default: str = "60/minute"
    rate_limit_upload: str = "10/minute"
    rate_limit_llm: str = "20/minute"
    rate_limit_auth: str = "20/minute"
    guest_daily_interview_cap: int = 5
    max_upload_mb: int = 5
    max_pdf_pages: int = 6
    retention_days: int = 30

    stt_model: str = "base"
    stt_language: str = ""
    stt_beam_size: int = 5
    stt_device: str = "cpu"
    stt_compute: str = "int8"
    stt_initial_prompt: str = ""
    tts_engine: Literal["browser", "piper", "edge-tts", "groq", "deepgram"] = "browser"
    piper_bin: str = "piper"
    piper_model: str = ""
    deepgram_api_key: str = ""
    deepgram_stt_model: str = "nova-3"
    deepgram_tts_model: str = "aura-2-thalia-en"
    enable_code_executor: bool = False

    sentry_dsn: str = ""
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = ""

    storage_dir: str = "./storage"
    ephemeral_storage: bool = False
    retention_cron_token: str = ""
    job_lease_seconds: int = 300
    livekit_enabled: bool = False
    livekit_url: str = "ws://127.0.0.1:7880"
    livekit_api_key: str = "devkey"
    livekit_api_secret: str = ""
    voice_api_url: str = "http://127.0.0.1:8001"
    stt_provider: Literal["auto", "local", "groq", "deepgram", "browser"] = "auto"
    stt_fast_model: Literal["whisper-large-v3-turbo"] = "whisper-large-v3-turbo"
    stt_verify_model: Literal["whisper-large-v3"] = "whisper-large-v3"
    stt_verify_uncertain: bool = True
    stt_timeout_s: float = 45.0
    enable_trusted_rag: bool = True
    rag_top_k: int = 4
    rag_backend: Literal["lightweight", "neural"] = "lightweight"
    quota_requests_minute: int = 30
    quota_requests_day: int = 1000
    quota_tokens_minute: int = 8000
    quota_tokens_day: int = 200000

    @property
    def effective_stt_provider(self) -> str:
        if self.stt_provider != "auto":
            return self.stt_provider
        if self.llm_mode == "online":
            if self.deepgram_api_key.strip():
                return "deepgram"
            if self.groq_api_key.strip() and self.groq_free_tier_confirmed:
                return "groq"
            return "browser"
        return "local"

    @field_validator("database_url", mode="before")
    @classmethod
    def _normalize_db_url(cls, value: object) -> str:
        return normalize_database_url(str(value or "sqlite:///./interviewx.db"))

    @field_validator("online_provider", mode="before")
    @classmethod
    def _normalize_online_provider(cls, value: object) -> str:
        return str(value or "groq").strip().lower() or "groq"

    @field_validator("env", mode="before")
    @classmethod
    def _normalize_env(cls, value: str) -> str:
        return str(value).strip().lower()

    @field_validator("privacy_mode", mode="before")
    @classmethod
    def _normalize_privacy(cls, value: str) -> str:
        return str(value).strip().lower()

    @field_validator("tts_engine", mode="before")
    @classmethod
    def _normalize_tts_engine(cls, value: object) -> str:
        clean = str(value or "browser").strip().lower().replace("_", "-")
        return clean or "browser"

    @field_validator("llm_provider_judge", "llm_fallback_provider", mode="before")
    @classmethod
    def _validate_optional_provider(cls, value: object) -> str:
        clean = str(value or "").strip().lower()
        if clean and clean not in _VALID_PROVIDERS:
            raise ValueError(f"Unsupported LLM provider override: {clean}")
        return clean

    @property
    def is_prod(self) -> bool:
        """Return True when running in production environment."""
        return self.env == "prod"

    @property
    def cors_origins_list(self) -> list[str]:
        """Return configured CORS origins; normalize bare Render hostnames and dev Vite origin."""
        origins: list[str] = []
        for raw in self.cors_origins.split(","):
            item = raw.strip().rstrip("/")
            if not item:
                continue
            if item != "*" and "://" not in item:
                item = f"https://{item}"
            origins.append(item)
        if not origins and not self.is_prod:
            return ["http://localhost:5173"]
        return origins

    def resolve_role_provider(self, role: str = "interviewer") -> str:
        """Return effective provider name for 'interviewer', 'judge', or 'fast'."""
        if self.llm_mode == "online":
            return self.online_provider
        if role == "judge" and self.llm_provider_judge:
            return self.llm_provider_judge
        return self.llm_provider

    def resolve_role_base_url(self, role: str = "interviewer") -> str:
        """Return effective base URL for role, defaulting Ollama to local port 11434."""
        prov = self.resolve_role_provider(role)
        if self.llm_mode == "online":
            return ONLINE_PROVIDER_BASE_URLS[prov]
        raw = self.llm_base_url_judge if (role == "judge" and self.llm_base_url_judge) else self.llm_base_url
        if not raw and prov == "ollama":
            return "http://localhost:11434"
        return raw

    def resolve_role_api_key(self, role: str = "interviewer") -> str:
        """Return effective API key for 'interviewer', 'judge', or 'fast'."""
        if self.llm_mode == "online":
            if self.online_provider == "gemini":
                return self.gemini_api_key.strip()
            if self.online_provider == "openrouter":
                return self.openrouter_api_key.strip()
            if self.online_provider == "nvidia":
                return self.nvidia_api_key.strip()
            return self.groq_api_key.strip()
        if role == "judge" and self.llm_api_key_judge:
            return self.llm_api_key_judge
        return self.llm_api_key

    def resolve_role_model(self, role: str = "interviewer") -> str:
        """Return configured model tag for 'interviewer', 'judge', or 'fast'."""
        prov = self.resolve_role_provider(role)
        if self.llm_mode == "online":
            overrides = {
                "interviewer": self.online_model_interviewer.strip(),
                "judge": self.online_model_judge.strip(),
                "fast": self.online_model_fast.strip(),
            }
            return overrides.get(role, "") or DEFAULT_ONLINE_MODELS[prov][role]
        if role == "judge":
            chosen = self.llm_model_judge or self.llm_model_interviewer
        else:
            chosen = self.llm_model_interviewer
        if chosen:
            return chosen
        if prov == "ollama":
            return "qwen2.5:1.5b"
        if prov == "openai_compat":
            return "llama-3.1-8b-instant"
        return "mock-deterministic-v1"

    def resolve_role_timeout(self, role: str = "interviewer") -> float:
        """Return configured per-call timeout in seconds for interviewer (30s) or judge (90s)."""
        if role == "judge":
            return float(self.llm_timeout_judge_s)
        return float(self.llm_timeout_interviewer_s)

    def resolve_jwt_secret(self) -> str:
        """Return JWT secret; allow ephemeral dev fallback only when ENV=dev."""
        if self.is_prod:
            self._validate_jwt_prod()
            return self.jwt_secret
        return self.jwt_secret or "dev-only-insecure-jwt-secret-key-32ch"

    def _validate_jwt_prod(self) -> None:
        """Enforce non-default JWT secret of at least 32 characters in prod."""
        secret = self.jwt_secret.strip()
        if secret.lower() in _DEFAULT_PLACEHOLDER_SECRETS or len(secret) < 32:
            raise ValueError(
                "JWT_SECRET must be set to a non-default value of at least 32 characters in prod"
            )

    def validate_llm_privacy(self) -> None:
        """Ensure PRIVACY_MODE=local permits only hosts in validated LOCAL_LLM_HOSTS."""
        parse_local_llm_hosts(self.local_llm_hosts)
        if self.privacy_mode != "local":
            return
        if self.effective_stt_provider in {"groq", "deepgram"}:
            raise ValueError("Cloud speech requires PRIVACY_MODE=cloud")
        if self.tts_engine in {"edge-tts", "groq", "deepgram"}:
            raise ValueError(
                f"PRIVACY_MODE=local forbids online {self.tts_engine}; use piper or browser SpeechSynthesis."
            )
        for role in ("interviewer", "judge"):
            prov = self.resolve_role_provider(role)
            if prov != "mock":
                target_url = self.resolve_role_base_url(role)
                if not is_allowed_local_llm_url(target_url, self.local_llm_hosts):
                    raise ValueError(
                        "PRIVACY_MODE=local forbids non-local LLM endpoints "
                        f"('{target_url}' is not in LOCAL_LLM_HOSTS={self.local_llm_hosts})"
                    )
        if self.llm_fallback_provider and self.llm_fallback_provider != "mock":
            fb_url = self.llm_base_url or (
                "http://localhost:11434" if self.llm_fallback_provider == "ollama" else ""
            )
            if not is_allowed_local_llm_url(fb_url, self.local_llm_hosts):
                raise ValueError(
                    "PRIVACY_MODE=local forbids non-local fallback LLM endpoints"
                )

    @field_validator("allow_paid_models", mode="before")
    @classmethod
    def _reject_paid_models(cls, value: object) -> bool:
        if value is False or (isinstance(value, str) and value.strip().lower() == "false"):
            return False
        raise ValueError("ALLOW_PAID_MODELS must be false")

    def validate_online_llm(self) -> None:
        """Require free-tier credentials for the active online provider and safe fallbacks."""
        if self.llm_mode != "online":
            return
        if self.privacy_mode != "cloud":
            raise ValueError("LLM_MODE=online requires PRIVACY_MODE=cloud")
        if self.online_provider == "groq":
            if not self.groq_api_key.strip() or not self.groq_free_tier_confirmed:
                raise ValueError("Set GROQ_API_KEY and confirm the Groq organization is on the Free tier")
        elif self.online_provider == "gemini":
            if not self.gemini_api_key.strip():
                raise ValueError("Set GEMINI_API_KEY when ONLINE_PROVIDER=gemini")
        elif self.online_provider == "nvidia":
            if not self.nvidia_api_key.strip():
                raise ValueError("Set NVIDIA_API_KEY when ONLINE_PROVIDER=nvidia")
        elif self.online_provider == "openrouter":
            if not self.openrouter_api_key.strip():
                raise ValueError("Set OPENROUTER_API_KEY when ONLINE_PROVIDER=openrouter")
            for role in ONLINE_ROLES:
                chosen = self.resolve_role_model(role)
                if chosen != "openrouter/free" and not _FREE_OPENROUTER_MODEL.fullmatch(chosen):
                    raise ValueError("OpenRouter models must be 'openrouter/free' or end in :free")
        if self.allow_mock_fallback or self.llm_fallback_provider or self.llm_fallback_model:
            raise ValueError("Online mode accepts only BACKUP_MODEL as a fallback")
        if self.enable_topic_coverage:
            raise ValueError("Online mode cannot use the existing Ollama topic coverage integration")
        backup = self.backup_model.strip()
        if backup and not _FREE_OPENROUTER_MODEL.fullmatch(backup):
            raise ValueError("BACKUP_MODEL must be an explicit OpenRouter model ID ending in :free")
        if backup and not self.openrouter_api_key.strip():
            raise ValueError("BACKUP_MODEL requires OPENROUTER_API_KEY")

    def validate_runtime(self) -> None:
        """Enforce strict production safety checks at application startup."""
        self.validate_online_llm()
        self.validate_llm_privacy()
        if not self.is_prod:
            return
        self._validate_jwt_prod()
        if self.allow_mock_fallback:
            raise ValueError("ALLOW_MOCK_FALLBACK must be false when ENV=prod")
        origins = self.cors_origins_list
        if not origins or "*" in origins:
            raise ValueError(
                "CORS_ORIGINS must be an explicit non-wildcard allow-list in prod"
            )
        if self.enable_code_executor:
            from app.services.code_executor import is_docker_available

            if not is_docker_available():
                raise ValueError(
                    "ENABLE_CODE_EXECUTOR=true requires Docker in prod (host fallback forbidden)"
                )


@lru_cache
def get_settings() -> Settings:
    """Load .env and return a cached Settings instance."""
    return Settings()
