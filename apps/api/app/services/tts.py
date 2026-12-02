"""Text-to-speech synthesis, disk caching, and privacy-guarded engine resolution."""

import hashlib
import re
import shutil
import subprocess
import uuid
from pathlib import Path

import httpx

from app.config import Settings, get_settings
from app.llm.base import PrivacyViolationError


class TTSUnavailableError(Exception):
    """Raised when server-side TTS is unconfigured, missing binaries, or fails."""


def resolve_piper_binary(settings: Settings | None = None) -> str | None:
    """Locate configured PIPER_BIN path or fallback executable on PATH."""
    cfg = settings or get_settings()
    configured = (cfg.piper_bin or "").strip() or "piper"
    cand = Path(configured)
    if cand.is_file():
        return str(cand)
    return shutil.which(configured) or (shutil.which("piper") if configured != "piper" else None)


def is_piper_available(settings: Settings | None = None) -> bool:
    """Return True only when both Piper binary and .onnx voice model file exist."""
    cfg = settings or get_settings()
    bin_path = resolve_piper_binary(cfg)
    model_raw = (cfg.piper_model or "").strip()
    if not bin_path or not model_raw:
        return False
    return Path(model_raw).is_file()


def get_tts_mode(settings: Settings | None = None) -> dict[str, str]:
    """Return active TTS engine mode, Piper readiness, and non-blocking UI notice."""
    cfg = settings or get_settings()
    if cfg.tts_engine == "deepgram":
        return {
            "engine": "deepgram",
            "available": "true" if cfg.privacy_mode == "cloud" and bool(cfg.deepgram_api_key.strip()) else "false",
            "message": "Deepgram Aura-2 speech active; browser fallback when unavailable.",
        }
    if cfg.tts_engine == "groq":
        return {"engine": "groq", "available": "true" if cfg.privacy_mode == "cloud" and cfg.groq_free_tier_confirmed else "false",
                "message": "Groq Orpheus English speech; short questions only, with browser fallback when unavailable."}
    if cfg.tts_engine == "piper":
        if is_piper_available(cfg):
            return {
                "engine": "piper",
                "available": "true",
                "message": "Local Piper neural TTS is active.",
            }
        return {
            "engine": "browser",
            "available": "false",
            "message": (
                "Piper local TTS is not installed or PIPER_MODEL is missing; "
                "using browser SpeechSynthesis fallback."
            ),
        }
    if cfg.tts_engine == "edge-tts":
        if cfg.privacy_mode != "cloud":
            return {
                "engine": "browser",
                "available": "false",
                "message": (
                    "Online edge-tts is disabled in PRIVACY_MODE=local; "
                    "using browser SpeechSynthesis fallback."
                ),
            }
        return {
            "engine": "edge-tts",
            "available": "true",
            "message": "Online edge-tts configured in cloud mode.",
        }
    return {
        "engine": "browser",
        "available": "true",
        "message": "Browser SpeechSynthesis is active.",
    }


def get_tts_cache_path(question_text: str, settings: Settings | None = None) -> Path:
    """Compute deterministic cache WAV path under STORAGE_DIR/tts_cache keyed by question hash."""
    cfg = settings or get_settings()
    clean = " ".join(question_text.strip().split())
    variant = f"{cfg.tts_engine}:{cfg.deepgram_tts_model}" if cfg.tts_engine == "deepgram" else cfg.tts_engine
    digest = hashlib.sha256(f"{variant}:{clean}".encode("utf-8")).hexdigest()
    cache_dir = Path(cfg.storage_dir).resolve() / "tts_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{digest}.wav"


def synthesize_question_audio(
    text: str,
    settings: Settings | None = None,
) -> tuple[Path, bool]:
    """Return (wav_path, cache_hit) using Piper or raise TTSUnavailableError cleanly."""
    cfg = settings or get_settings()
    clean = " ".join(text.strip().split())
    if not clean:
        raise TTSUnavailableError("Question text is empty.")

    if cfg.tts_engine == "deepgram":
        return _synthesize_deepgram(clean, cfg)

    if cfg.tts_engine == "groq":
        return _synthesize_groq(clean, cfg)

    if cfg.tts_engine == "edge-tts":
        if cfg.privacy_mode != "cloud":
            raise PrivacyViolationError(
                "edge-tts requires PRIVACY_MODE=cloud; online TTS is blocked in local mode."
            )
        raise TTSUnavailableError(
            "Online edge-tts requires PRIVACY_MODE=cloud; use Piper or browser SpeechSynthesis."
        )

    if cfg.tts_engine != "piper":
        raise TTSUnavailableError("Server audio disabled while TTS_ENGINE=browser.")

    cache_path = get_tts_cache_path(clean, cfg)
    if cache_path.exists() and cache_path.stat().st_size > 44:
        return cache_path, True

    piper_bin = resolve_piper_binary(cfg)
    model_raw = (cfg.piper_model or "").strip()
    if not piper_bin or not model_raw or not Path(model_raw).is_file():
        raise TTSUnavailableError(
            "Piper local TTS is not installed or PIPER_MODEL (.onnx) is missing."
        )

    tmp_wav = cache_path.with_name(f"{cache_path.stem}.{uuid.uuid4().hex}.tmp.wav")
    try:
        subprocess.run(
            [piper_bin, "--model", str(Path(model_raw)), "--output_file", str(tmp_wav)],
            input=clean,
            text=True,
            capture_output=True,
            timeout=20,
            check=True,
        )
        if not tmp_wav.exists() or tmp_wav.stat().st_size <= 44:
            raise TTSUnavailableError("Piper produced an empty audio file.")
        tmp_wav.replace(cache_path)
        return cache_path, False
    except (subprocess.SubprocessError, OSError) as exc:
        raise TTSUnavailableError(f"Piper synthesis failed: {exc}") from exc
    finally:
        tmp_wav.unlink(missing_ok=True)


def synthesize_with_edge_tts(text: str, settings: Settings | None = None) -> Path:
    """Cloud-only TTS hook; strictly blocked under PRIVACY_MODE=local (no network call)."""
    cfg = settings or get_settings()
    if cfg.privacy_mode != "cloud":
        raise PrivacyViolationError(
            "PRIVACY_MODE=local forbids online edge-tts; local chain is Piper then browser SpeechSynthesis."
        )
    raise TTSUnavailableError(f"edge-tts client is not enabled in this build (text len={len(text)}).")


def _write_wav_cache(cached: Path, content: bytes) -> Path:
    temporary = cached.with_name(f"{cached.stem}.{uuid.uuid4().hex}.tmp.wav")
    try:
        temporary.write_bytes(content)
        temporary.replace(cached)
    finally:
        temporary.unlink(missing_ok=True)
    return cached


def _synthesize_deepgram(text: str, settings: Settings) -> tuple[Path, bool]:
    from app.llm.base import LLMError, LLMQuotaError, LLMResult
    from app.services.provider_meter import metered_call

    if settings.privacy_mode != "cloud":
        raise PrivacyViolationError("Deepgram speech requires cloud processing consent.")
    api_key = settings.deepgram_api_key.strip()
    if not api_key:
        raise TTSUnavailableError("DEEPGRAM_API_KEY is missing; using browser voice fallback.")
    if len(text) > 2000:
        raise TTSUnavailableError("This question exceeds the Deepgram 2000-character limit; using browser voice.")
    cached = get_tts_cache_path(text, settings)
    if cached.exists() and cached.stat().st_size > 44:
        return cached, True
    content = b""
    tts_model = settings.deepgram_tts_model.strip() or "aura-2-thalia-en"

    def dispatch() -> LLMResult:
        nonlocal content
        response = httpx.post(
            "https://api.deepgram.com/v1/speak",
            params={
                "model": tts_model,
                "encoding": "linear16",
                "container": "wav",
                "sample_rate": "24000",
            },
            headers={
                "Authorization": f"Token {api_key}",
                "Content-Type": "application/json",
            },
            json={"text": text},
            timeout=30,
        )
        if response.status_code == 429:
            raise LLMQuotaError("Deepgram speech quota exhausted")
        if not response.is_success:
            raise TTSUnavailableError(
                f"Deepgram speech unavailable (HTTP {response.status_code}); using the browser voice."
            )
        if not response.content.startswith(b"RIFF"):
            raise TTSUnavailableError("Deepgram speech returned an unsupported audio format; using the browser voice.")
        content = response.content
        return LLMResult(
            text="",
            model=tts_model,
            provider="deepgram-tts",
            usage={"prompt_tokens": len(text), "completion_tokens": 0},
            finish_reason="audio",
        )

    budget = settings.model_copy(
        update={
            "quota_requests_minute": 60,
            "quota_requests_day": 5000,
            "quota_tokens_minute": 40000,
            "quota_tokens_day": 500000,
        }
    )
    try:
        metered_call(
            budget,
            "deepgram-tts",
            tts_model,
            [{"role": "user", "content": text}],
            None,
            len(text),
            dispatch,
        )
    except (LLMError, httpx.HTTPError) as exc:
        raise TTSUnavailableError("Deepgram speech paused; using the browser voice.") from exc
    return _write_wav_cache(cached, content), False


def _synthesize_groq(text: str, settings: Settings) -> tuple[Path, bool]:
    from app.llm.base import LLMError, LLMQuotaError, LLMResult
    from app.services.provider_meter import metered_call

    if settings.privacy_mode != "cloud":
        raise PrivacyViolationError("Groq speech requires cloud processing consent.")
    if not settings.groq_free_tier_confirmed or not settings.groq_api_key:
        raise TTSUnavailableError("Confirm the Groq Free tier before enabling cloud speech.")
    if len(text) > 200:
        raise TTSUnavailableError("This question exceeds the cloud speech limit; using the browser voice.")
    cached = get_tts_cache_path(text, settings)
    if cached.exists() and cached.stat().st_size > 44:
        return cached, True
    content = b""

    def dispatch() -> LLMResult:
        nonlocal content
        response = httpx.post("https://api.groq.com/openai/v1/audio/speech",
            headers={"Authorization": f"Bearer {settings.groq_api_key}"}, timeout=30,
            json={"model": "canopylabs/orpheus-v1-english", "input": text, "voice": "hannah", "response_format": "wav"})
        if response.status_code == 429:
            raise LLMQuotaError("Free speech quota exhausted")
        if not response.is_success:
            code = "provider_rejected"
            try:
                raw_code = str(response.json().get("error", {}).get("code", ""))
                if re.fullmatch(r"[a-z_]{1,64}", raw_code):
                    code = raw_code
            except (ValueError, AttributeError):
                pass
            raise TTSUnavailableError(f"Cloud speech unavailable (HTTP {response.status_code}, {code}); using the browser voice.")
        if not response.content.startswith(b"RIFF"):
            raise TTSUnavailableError("Cloud speech returned an unsupported audio format; using the browser voice.")
        content = response.content
        return LLMResult(text="", model="canopylabs/orpheus-v1-english", provider="groq-tts",
                         usage={"prompt_tokens": len(text), "completion_tokens": 0}, finish_reason="audio")

    budget = settings.model_copy(update={"quota_requests_minute": 10, "quota_requests_day": 100,
                                         "quota_tokens_minute": 1200, "quota_tokens_day": 3600})
    try:
        metered_call(budget, "groq-tts", "canopylabs/orpheus-v1-english",
                     [{"role": "user", "content": text}], None, len(text), dispatch)
    except (LLMError, httpx.HTTPError) as exc:
        raise TTSUnavailableError("Cloud speech paused; using the browser voice.") from exc
    return _write_wav_cache(cached, content), False


def synthesize_with_piper(text: str, settings: Settings | None = None) -> Path | None:
    """Synthesize speech with local Piper CLI when available, returning None on fallback."""
    try:
        wav_path, _ = synthesize_question_audio(text, settings=settings)
        return wav_path
    except (TTSUnavailableError, PrivacyViolationError):
        return None
