"""Tests for Groq Whisper transcription and selective verification."""

from pathlib import Path

import httpx
import pytest
import respx

from app.services.cloud_stt import (
    DEEPGRAM_LISTEN_URL,
    GROQ_TRANSCRIPTIONS_URL,
    CloudSTTQuotaError,
    CloudSTTUnavailableError,
    DeepgramSTTProvider,
    GroqWhisperProvider,
)


def _audio_file(tmp_path: Path) -> Path:
    audio = tmp_path / "answer.wav"
    audio.write_bytes(b"RIFF" + b"\x00" * 64)
    return audio


def _transcript(
    text: str,
    *,
    avg_logprob: float = -0.1,
    no_speech_prob: float = 0.01,
) -> dict[str, object]:
    return {
        "text": text,
        "language": "en",
        "words": [
            {"word": word, "start": index * 0.2, "end": index * 0.2 + 0.15}
            for index, word in enumerate(text.split())
        ],
        "segments": [
            {
                "start": 0.0,
                "end": 2.0,
                "text": text,
                "avg_logprob": avg_logprob,
                "no_speech_prob": no_speech_prob,
                "compression_ratio": 1.3,
            }
        ],
    }


@respx.mock
def test_fast_transcription_sends_sanitized_glossary_and_keeps_metadata(
    tmp_path: Path,
) -> None:
    route = respx.post(GROQ_TRANSCRIPTIONS_URL).respond(
        200, json=_transcript("We used FastAPI with pgvector")
    )
    output = GroqWhisperProvider("test-key").transcribe(
        _audio_file(tmp_path),
        2.0,
        resume_skills=["FastAPI", "pgvector", "person@example.com"],
        role_topics=["HNSW indexing"],
    )

    assert route.call_count == 1
    body = route.calls.last.request.content
    assert b"whisper-large-v3-turbo" in body
    assert b"FastAPI" in body and b"pgvector" in body and b"HNSW indexing" in body
    assert b"person%40example.com" not in body and b"person@example.com" not in body
    assert b"verbose_json" in body and b"segment" in body and b"word" in body
    assert output.text == "We used FastAPI with pgvector"
    assert output.raw_text == output.confirmed_text == output.text
    assert output.verification_used is False
    assert output.requires_confirmation is False
    assert output.quality_flags == ()
    assert output.avg_logprob == pytest.approx(-0.1)
    assert output.no_speech_prob == pytest.approx(0.01)
    assert len(output.words) == 5


@respx.mock
def test_uncertain_transcript_uses_large_v3_and_requests_confirmation_on_disagreement(
    tmp_path: Path,
) -> None:
    route = respx.post(GROQ_TRANSCRIPTIONS_URL).mock(
        side_effect=[
            httpx.Response(
                200,
                json=_transcript(
                    "We used fast API with vector", avg_logprob=-0.8, no_speech_prob=0.1
                ),
            ),
            httpx.Response(200, json=_transcript("We used FastAPI with pgvector and HNSW")),
        ]
    )
    output = GroqWhisperProvider("test-key").transcribe(
        _audio_file(tmp_path), 3.0, resume_skills=["FastAPI", "pgvector", "HNSW"]
    )

    assert route.call_count == 2
    assert b"whisper-large-v3-turbo" in route.calls[0].request.content
    assert b"whisper-large-v3" in route.calls[1].request.content
    assert output.raw_text == "We used fast API with vector"
    assert output.confirmed_text == output.text == "We used FastAPI with pgvector and HNSW"
    assert output.verification_used is True
    assert output.requires_confirmation is True
    assert output.quality_flags == ("low_logprob",)
    assert output.engine == "groq-whisper-large-v3-verified"


@respx.mock
def test_quota_retry_after_opens_provider_cooldown(tmp_path: Path) -> None:
    route = respx.post(GROQ_TRANSCRIPTIONS_URL).respond(
        429, headers={"Retry-After": "90"}
    )
    now = [100.0]
    provider = GroqWhisperProvider("test-key", time_fn=lambda: now[0])

    with pytest.raises(CloudSTTQuotaError) as first:
        provider.transcribe(_audio_file(tmp_path), 1.0)
    assert first.value.retry_after_s == 90.0

    now[0] = 110.0
    with pytest.raises(CloudSTTQuotaError) as second:
        provider.transcribe(_audio_file(tmp_path), 1.0)
    assert second.value.retry_after_s == pytest.approx(80.0)
    assert route.call_count == 1


@respx.mock
def test_transport_failure_maps_to_safe_unavailable_error(tmp_path: Path) -> None:
    respx.post(GROQ_TRANSCRIPTIONS_URL).mock(
        side_effect=httpx.ConnectTimeout("provider timeout")
    )
    with pytest.raises(CloudSTTUnavailableError, match="timed out"):
        GroqWhisperProvider("test-key").transcribe(_audio_file(tmp_path), 1.0)


def test_api_key_is_required() -> None:
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        GroqWhisperProvider("")
    with pytest.raises(ValueError, match="DEEPGRAM_API_KEY"):
        DeepgramSTTProvider("")


@respx.mock
def test_deepgram_nova3_sends_keyterms_without_pii_and_extracts_timings(
    tmp_path: Path,
) -> None:
    route = respx.post(DEEPGRAM_LISTEN_URL).respond(
        200,
        json={
            "results": {
                "channels": [
                    {
                        "detected_language": "en",
                        "alternatives": [
                            {
                                "transcript": "We scaled FastAPI with Redis.",
                                "confidence": 0.96,
                                "words": [
                                    {"word": "we", "punctuated_word": "We", "start": 0.1, "end": 0.25},
                                    {"word": "scaled", "punctuated_word": "scaled", "start": 0.3, "end": 0.55},
                                    {"word": "fastapi", "punctuated_word": "FastAPI", "start": 0.6, "end": 0.95},
                                ],
                            }
                        ],
                    }
                ],
                "utterances": [{"start": 0.1, "end": 0.95}],
            }
        },
    )
    out = DeepgramSTTProvider("dg-key").transcribe(
        _audio_file(tmp_path),
        2.0,
        resume_skills=["FastAPI", "Redis", "secret@example.com"],
        role_topics=["Caching"],
    )
    assert route.call_count == 1
    req = route.calls.last.request
    assert req.headers["Authorization"] == "Token dg-key"
    assert "model=nova-3" in str(req.url)
    assert "keyterm=FastAPI" in str(req.url) and "secret" not in str(req.url)
    assert out.text == "We scaled FastAPI with Redis."
    assert out.engine == "deepgram-nova-3"
    assert out.requires_confirmation is False
    assert out.speech_segments == [(0.1, 0.95)]
    assert len(out.words) == 3


@respx.mock
def test_deepgram_low_confidence_flags_confirmation_and_429_opens_cooldown(
    tmp_path: Path,
) -> None:
    route = respx.post(DEEPGRAM_LISTEN_URL).mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "results": {
                        "channels": [
                            {"alternatives": [{"transcript": "unclear audio", "confidence": 0.42, "words": []}]}
                        ]
                    }
                },
            ),
            httpx.Response(429, headers={"Retry-After": "45"}),
        ]
    )
    now = [10.0]
    provider = DeepgramSTTProvider("dg-key", time_fn=lambda: now[0])
    low = provider.transcribe(_audio_file(tmp_path), 1.0)
    assert low.requires_confirmation is True
    assert low.quality_flags == ("low_confidence",)

    with pytest.raises(CloudSTTQuotaError) as err:
        provider.transcribe(_audio_file(tmp_path), 1.0)
    assert err.value.retry_after_s == 45.0
    assert route.call_count == 2
