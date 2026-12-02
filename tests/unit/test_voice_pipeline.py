"""Unit and integration tests for Phase 6 voice upload, ffmpeg, STT, metrics, and fallback."""

import io
import math
import struct
import subprocess
import wave
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from sqlalchemy import select

from app.config import Settings
from app.db.models import Answer, Resume
from app.db.session import create_db_engine, create_session_factory
from app.main import create_app
from app.services.stt import (
    TranscriptionOutput,
    WordTiming,
    compute_metrics_from_transcription,
    convert_to_16khz_mono_wav,
    resolve_ffmpeg_executable,
)
from app.services.tts import get_tts_mode


def test_cloud_audio_requires_consent_and_preserves_raw_and_corrected_text(tmp_path, monkeypatch):
    client, headers, iv_id, q_id, storage = _setup_interview(tmp_path)
    cfg = client.app.state.settings
    cfg.stt_provider = "groq"
    cfg.privacy_mode = "cloud"
    cfg.groq_api_key = "test-speech-key"
    output = TranscriptionOutput(
        text="We used pgvector with HNSW indexing.", raw_text="We used PG vector.",
        requires_confirmation=True, verification_used=True, quality_flags=("low_logprob",),
        language="en", duration_s=1, words=[], speech_segments=[], engine="groq-whisper", real_time_factor=.1,
    )
    monkeypatch.setattr("app.api.v1.interviews.get_groq_whisper_provider",
                        lambda *args, **kwargs: SimpleNamespace(transcribe=lambda *a, **k: output))
    try:
        def upload():
            return client.post(f"/api/v1/interviews/{iv_id}/audio", headers=headers,
                               data={"question_id": q_id}, files={"file": ("voice.wav", _make_wav_bytes(1), "audio/wav")})
        assert upload().status_code == 422
        factory = create_session_factory(create_db_engine(cfg))
        with factory() as db:
            db.scalar(select(Resume)).cloud_consent_at = datetime.now(timezone.utc)
            db.commit()
        response = upload()
        assert response.status_code == 200
        assert response.json()["requires_confirmation"] is True
        assert response.json()["raw_transcript"] == "We used PG vector."
        corrected = "We used PostgreSQL with pgvector and HNSW indexing."
        assert client.post(f"/api/v1/interviews/{iv_id}/answers", headers=headers,
                           json={"question_id": q_id, "text": corrected}).status_code == 200
        with factory() as db:
            answer = db.scalar(select(Answer))
            assert answer.raw_transcript == "We used PG vector."
            assert answer.confirmed_transcript == answer.text == corrected
        assert list((storage / "audio_tmp").glob("*")) == []
    finally:
        client.__exit__(None, None, None)


def _make_wav_bytes(duration_s: float = 2.0, freq_hz: float = 440.0, sample_rate: int = 22050) -> bytes:
    buf = io.BytesIO()
    n_frames = int(duration_s * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_frames):
            val = int(12000 * math.sin(2.0 * math.pi * freq_hz * (i / sample_rate)))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def _make_pdf_bytes() -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.drawString(50, 740, "Candidate Name")
    c.drawString(50, 720, "Skills: Python, FastAPI, SQL, Docker, Git")
    c.drawString(50, 700, "Projects: RAG API using pgvector and FastAPI")
    c.drawString(50, 680, "Education: B.Tech Computer Science")
    c.showPage()
    c.save()
    return buf.getvalue()


def _setup_interview(tmp_path: Path) -> tuple[TestClient, dict[str, str], str, str, Path]:
    storage = tmp_path / "storage"
    cfg = Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'voice.db'}",
        storage_dir=str(storage),
        llm_provider="mock",
    )
    app = create_app(cfg)
    client = TestClient(app)
    client.__enter__()

    token = client.post("/api/v1/auth/guest").json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    resume_id = client.post(
        "/api/v1/resumes",
        headers=headers,
        files={"file": ("cv.pdf", _make_pdf_bytes(), "application/pdf")},
    ).json()["resume_id"]

    iv = client.post(
        "/api/v1/interviews",
        headers=headers,
        json={"resume_id": resume_id, "role": "genai_engineer", "level": "junior", "mode": "voice", "num_questions": 4},
    ).json()
    return client, headers, iv["interview_id"], iv["question"]["id"], storage


def test_ffmpeg_converts_audio_to_16khz_mono_wav(tmp_path: Path) -> None:
    """Bundled ffmpeg converts input audio (OGG/WAV) to 16 kHz mono WAV cleanly."""
    ffmpeg_bin = resolve_ffmpeg_executable()
    src_wav = tmp_path / "src.wav"
    src_wav.write_bytes(_make_wav_bytes(duration_s=1.2, sample_rate=44100))
    src_ogg = tmp_path / "src.ogg"
    subprocess.run([ffmpeg_bin, "-y", "-i", str(src_wav), "-c:a", "libopus", str(src_ogg)], check=True, capture_output=True)

    out_wav = tmp_path / "out_16k.wav"
    dur = convert_to_16khz_mono_wav(src_ogg, out_wav)
    assert 1.0 <= dur <= 1.5
    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000


def test_five_sample_voice_recordings_return_metrics_and_delete_audio_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Five audio uploads return transcripts, delivery metrics, and purge temp audio files."""
    samples = [
        ("We chose pgvector because SQL tenant filtering kept p95 latency below 40 milliseconds.", 22.0, 0),
        ("Um actually maybe I think we used Redis caching to reduce database load.", 18.0, 1),
        ("Loopback circuit breakers open after five failures and probe recovery after sixty seconds.", 20.0, 0),
        ("Humne QLoRA 4-bit quantization use kiya kyunki T4 GPU par VRAM sirf sixteen GB hai.", 25.0, 1),
        ("PII gets redacted before cloud calls while local mode blocks non localhost providers.", 21.0, 3),
    ]

    def _fake_transcribe(wav_path: Path, duration_s: float, *, settings=None) -> TranscriptionOutput:
        idx = int(getattr(_fake_transcribe, "idx", 0))
        _fake_transcribe.idx = idx + 1  # type: ignore[attr-defined]
        text, dur, pauses = samples[idx % len(samples)]
        tokens = text.split()
        words = []
        t = 0.4
        step = max(dur / max(len(tokens), 1), 0.25)
        for w_idx, tok in enumerate(tokens):
            if pauses > 0 and w_idx == 2:
                t += 2.4 * pauses
            words.append(WordTiming(word=tok, start=t, end=t + 0.2))
            t += step
        return TranscriptionOutput(
            text=text,
            language="en",
            duration_s=dur,
            words=words,
            speech_segments=[(0.4, t)],
            engine="faster-whisper-base-int8",
            real_time_factor=0.18,
        )

    monkeypatch.setattr("app.api.v1.interviews.transcribe_with_faster_whisper", _fake_transcribe)

    client, headers, iv_id, q_id, storage = _setup_interview(tmp_path)
    try:
        wav_bytes = _make_wav_bytes(duration_s=1.0)
        for i in range(5):
            res = client.post(
                f"/api/v1/interviews/{iv_id}/audio",
                headers=headers,
                data={"question_id": q_id, "keep_audio": "false"},
                files={"file": (f"sample_{i}.wav", wav_bytes, "audio/wav")},
            )
            assert res.status_code == 200
            body = res.json()
            assert body["fallback_to_text"] is False
            assert body["transcript"] == samples[i][0]
            assert body["delivery_metrics"]["confidence_score"] in (1, 2, 3, 4, 5)
            assert body["audio_retained"] is False

        # Audio deleted immediately when keep_audio=false
        assert list((storage / "audio").glob("*")) == [] if (storage / "audio").exists() else True
        assert list((storage / "audio_tmp").glob("*")) == []

        # Confirm corrected transcript text while retaining delivery metrics from audio
        ans_res = client.post(
            f"/api/v1/interviews/{iv_id}/answers",
            headers=headers,
            json={"question_id": q_id, "text": "Corrected transcript: PII gets redacted before any cloud LLM call with strict schemas."},
        )
        assert ans_res.status_code == 200
    finally:
        client.__exit__(None, None, None)


def test_stt_unavailable_falls_back_gracefully_to_text_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing/broken STT returns clear fallback_to_text=True response instead of 500."""

    def _broken_stt(*args, **kwargs):
        raise RuntimeError("faster-whisper model unavailable")

    monkeypatch.setattr("app.api.v1.interviews.transcribe_with_faster_whisper", _broken_stt)

    client, headers, iv_id, q_id, _ = _setup_interview(tmp_path)
    try:
        res = client.post(
            f"/api/v1/interviews/{iv_id}/audio",
            headers=headers,
            data={"question_id": q_id},
            files={"file": ("ans.wav", _make_wav_bytes(duration_s=0.8), "audio/wav")},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["fallback_to_text"] is True
        assert "type your answer" in body["message"].lower()
    finally:
        client.__exit__(None, None, None)


def test_audio_upload_rejects_oversized_and_invalid_files(tmp_path: Path) -> None:
    """Uploads >10 MB or invalid media signatures are rejected cleanly."""
    client, headers, iv_id, q_id, _ = _setup_interview(tmp_path)
    try:
        res_bad = client.post(
            f"/api/v1/interviews/{iv_id}/audio",
            headers=headers,
            data={"question_id": q_id},
            files={"file": ("bad.txt", b"plain text not audio", "text/plain")},
        )
        assert res_bad.status_code == 415

        res_big = client.post(
            f"/api/v1/interviews/{iv_id}/audio",
            headers=headers,
            data={"question_id": q_id},
            files={"file": ("big.wav", b"RIFF" + b"0" * (10 * 1024 * 1024 + 10), "audio/wav")},
        )
        assert res_big.status_code == 413
    finally:
        client.__exit__(None, None, None)


def test_tts_defaults_to_browser_mode_and_pause_metric_calculation() -> None:
    """TTS defaults to browser mode; long pause counting detects >2.0s silences."""
    assert get_tts_mode(Settings(_env_file=None))["engine"] == "browser"
    tx = TranscriptionOutput(
        text="We used pgvector because relational filtering kept latency low",
        language="en",
        duration_s=15.0,
        words=[
            WordTiming("We", 0.5, 0.7),
            WordTiming("used", 3.2, 3.5),  # 2.5s pause
            WordTiming("pgvector", 6.0, 6.4),  # 2.5s pause
            WordTiming("because", 6.6, 6.9),
        ],
        speech_segments=[(0.5, 6.9)],
        engine="test",
        real_time_factor=0.1,
    )
    metrics = compute_metrics_from_transcription(tx)
    assert metrics.pause_count_long == 2
