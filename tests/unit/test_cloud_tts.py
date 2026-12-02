"""Cloud speech privacy, length limits, caching and safe fallback tests."""

import httpx
import pytest
import respx

from app.config import Settings
from app.llm.base import PrivacyViolationError
from app.services.tts import TTSUnavailableError, synthesize_question_audio


def settings(tmp_path, **changes):
    return Settings(_env_file=None, tts_engine="groq", groq_api_key="test", groq_free_tier_confirmed=True,
                    storage_dir=str(tmp_path), **changes)


def test_cloud_tts_refuses_local_privacy(tmp_path):
    with pytest.raises(PrivacyViolationError):
        synthesize_question_audio("Explain your approach.", settings(tmp_path, privacy_mode="local"))


@respx.mock
def test_cloud_tts_caches_audio_and_rejects_long_questions_before_dispatch(tmp_path):
    route = respx.post("https://api.groq.com/openai/v1/audio/speech").mock(return_value=httpx.Response(
        200, content=b"RIFF" + b"\0" * 100))
    cfg = settings(tmp_path, privacy_mode="cloud")
    path, cached = synthesize_question_audio("Explain your approach.", cfg)
    assert path.exists() and not cached
    assert synthesize_question_audio("Explain your approach.", cfg)[1]
    with pytest.raises(TTSUnavailableError):
        synthesize_question_audio("x" * 201, cfg)
    assert route.call_count == 1


@respx.mock
def test_cloud_tts_quota_returns_safe_fallback(tmp_path):
    respx.post("https://api.groq.com/openai/v1/audio/speech").respond(429)
    with pytest.raises(TTSUnavailableError, match="paused"):
        synthesize_question_audio("Explain your approach.", settings(tmp_path, privacy_mode="cloud"))


@respx.mock
def test_deepgram_tts_caches_wav_respects_privacy_and_limit(tmp_path):
    dg_local = Settings(
        _env_file=None,
        tts_engine="deepgram",
        deepgram_api_key="dg-key",
        privacy_mode="local",
        storage_dir=str(tmp_path),
    )
    with pytest.raises(PrivacyViolationError):
        synthesize_question_audio("Explain caching.", dg_local)

    dg_cloud = dg_local.model_copy(update={"privacy_mode": "cloud"})
    route = respx.post("https://api.deepgram.com/v1/speak").mock(
        return_value=httpx.Response(200, content=b"RIFF" + b"\0" * 100)
    )
    wav_path, cached = synthesize_question_audio("Explain caching.", dg_cloud)
    assert wav_path.exists() and not cached
    assert route.calls.last.request.headers["Authorization"] == "Token dg-key"
    assert "model=aura-2-thalia-en" in str(route.calls.last.request.url)
    assert synthesize_question_audio("Explain caching.", dg_cloud)[1]
    with pytest.raises(TTSUnavailableError, match="2000-character"):
        synthesize_question_audio("x" * 2001, dg_cloud)
    assert route.call_count == 1
