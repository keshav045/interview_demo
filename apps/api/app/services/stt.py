"""Audio validation, ffmpeg 16kHz WAV conversion, Silero VAD, and faster-whisper STT."""

import inspect
import re
import shutil
import subprocess
import time
import uuid
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.config import Settings, get_settings
from app.core.errors import AppError
from app.core.logging import get_logger
from app.schemas.scoring import DeliveryMetrics
from app.services.delivery_metrics import compute_delivery_metrics

logger = get_logger("app.services.stt")

MAX_AUDIO_BYTES = 10 * 1024 * 1024
MAX_AUDIO_DURATION_S = 180.0
_MAX_PROMPT_TOKENS = 180

_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_PHONE_RE = re.compile(r"(?:\+?\d[\d\s\-().]{6,}\d)")
_PII_NOISE_RE = re.compile(
    r"\b(?:email|phone|mobile|address|street|pincode|zip\s*code|candidate)\b",
    re.IGNORECASE,
)

_AUDIO_EXT_BY_SIG: list[tuple[bytes, str]] = [
    (b"RIFF", "wav"),
    (b"OggS", "ogg"),
    (b"\x1a\x45\xdf\xa3", "webm"),
    (b"ID3", "mp3"),
    (b"\xff\xfb", "mp3"),
    (b"fLaC", "flac"),
]

_WHISPER_CACHE: dict[tuple[str, str, str], Any] = {}


def _clean_vocab_term(raw: str) -> str:
    term = " ".join(str(raw).strip().split())
    if not term or len(term) < 2 or len(term) > 48:
        return ""
    if _EMAIL_RE.search(term) or _URL_RE.search(term) or _PHONE_RE.search(term):
        return ""
    if _PII_NOISE_RE.search(term):
        return ""
    return term


def build_stt_domain_prompt(
    resume_skills: Sequence[str] = (),
    role_topics: Sequence[str] = (),
    custom_prompt: str = "",
) -> tuple[str, str]:
    """Build sanitized non-PII domain vocabulary initial_prompt and hotwords (<200 tokens)."""
    seen: set[str] = set()
    terms: list[str] = []
    for raw in [*resume_skills, *role_topics]:
        cleaned = _clean_vocab_term(raw)
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            terms.append(cleaned)

    base = _EMAIL_RE.sub("", _PHONE_RE.sub("", _URL_RE.sub("", custom_prompt or ""))).strip()
    base_words = [w for w in base.split() if w][:60]
    prefix_words = ["Technical", "interview", "terms:"] if terms else []
    budget = _MAX_PROMPT_TOKENS - len(base_words) - len(prefix_words)

    chosen_terms: list[str] = []
    used_words = 0
    for term in terms:
        wc = len(term.split())
        if used_words + wc > max(0, budget):
            break
        chosen_terms.append(term)
        used_words += wc

    hotwords = ", ".join(chosen_terms)
    parts: list[str] = []
    if base_words:
        parts.append(" ".join(base_words))
    if chosen_terms:
        parts.append(f"Technical interview terms: {hotwords}.")
    return " ".join(parts).strip(), hotwords


@dataclass
class WordTiming:
    """Single word with start and end timestamps in seconds."""

    word: str
    start: float
    end: float


@dataclass
class TranscriptionOutput:
    """Normalized transcription and timestamp extraction result."""

    text: str
    language: str
    duration_s: float
    words: list[WordTiming]
    speech_segments: list[tuple[float, float]]
    engine: str
    real_time_factor: float
    raw_text: str | None = None
    confirmed_text: str | None = None
    requires_confirmation: bool = False
    verification_used: bool = False
    quality_flags: tuple[str, ...] = ()
    avg_logprob: float | None = None
    no_speech_prob: float | None = None


def resolve_ffmpeg_executable() -> str:
    """Locate ffmpeg on PATH or via imageio-ffmpeg bundle."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception as exc:
        raise RuntimeError("ffmpeg binary is not installed") from exc


def validate_and_store_audio(
    filename: str,
    content: bytes,
    *,
    keep_audio: bool,
    settings: Settings | None = None,
) -> Path:
    """Validate audio size and magic signature and save to temporary or retention dir."""
    cfg = settings or get_settings()
    if not content:
        raise AppError(400, "EMPTY_AUDIO", "Uploaded audio file is empty.")
    if len(content) > MAX_AUDIO_BYTES:
        raise AppError(413, "AUDIO_TOO_LARGE", "Audio upload exceeds 10 MB limit.")

    ext = ""
    for sig, detected in _AUDIO_EXT_BY_SIG:
        if content.startswith(sig):
            ext = detected
            break
    if not ext and len(content) >= 12 and content[4:8] == b"ftyp":
        ext = "m4a"
    if not ext:
        suffix = Path(filename or "").suffix.lower().lstrip(".")
        if suffix not in {"webm", "opus", "ogg", "wav", "mp3", "m4a"}:
            raise AppError(
                415,
                "UNSUPPORTED_AUDIO_TYPE",
                "Only WebM/Opus, OGG, WAV, MP3, or M4A audio uploads are accepted.",
            )
        ext = suffix

    subdir = "audio" if keep_audio else "audio_tmp"
    target_dir = Path(cfg.storage_dir).resolve() / subdir
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / f"{uuid.uuid4().hex}.{ext}"
    target_path.write_bytes(content)
    return target_path


def convert_to_16khz_mono_wav(input_path: Path, output_wav: Path) -> float:
    """Convert input audio to 16 kHz mono PCM WAV via ffmpeg and enforce 3-minute max."""
    ffmpeg_bin = resolve_ffmpeg_executable()
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "wav",
        str(output_wav),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=25)
    except subprocess.TimeoutExpired as exc:
        raise AppError(422, "AUDIO_CONVERSION_TIMEOUT", "Audio conversion timed out.") from exc

    if res.returncode != 0 or not output_wav.exists():
        raise AppError(422, "INVALID_AUDIO", "Failed to decode uploaded audio stream.")

    with wave.open(str(output_wav), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        duration_s = float(frames) / float(max(rate, 1))

    if duration_s > MAX_AUDIO_DURATION_S:
        raise AppError(
            422,
            "AUDIO_TOO_LONG",
            f"Audio recording is {duration_s:.1f}s; maximum allowed is 180s (3 minutes).",
        )
    return round(duration_s, 3)


def _get_whisper_model(model_name: str, device: str, compute_type: str) -> Any:
    key = (model_name, device, compute_type)
    if key not in _WHISPER_CACHE:
        from faster_whisper import WhisperModel

        _WHISPER_CACHE[key] = WhisperModel(model_name, device=device, compute_type=compute_type)
    return _WHISPER_CACHE[key]


def _load_16khz_mono_float32(wav_path: Path) -> Any:
    """Load 16 kHz mono PCM WAV directly into float32 numpy array without PyAV."""
    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _silero_speech_segments(wav_path: Path) -> list[tuple[float, float]]:
    """Run Silero VAD bundled with faster-whisper to locate speech segments in seconds."""
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        audio = _load_16khz_mono_float32(wav_path)
        ts = get_speech_timestamps(audio, vad_options=VadOptions(min_silence_duration_ms=400))
        return [(round(seg["start"] / 16000.0, 3), round(seg["end"] / 16000.0, 3)) for seg in ts]
    except Exception:
        return []


def transcribe_with_faster_whisper(
    wav_path: Path,
    duration_s: float,
    *,
    settings: Settings | None = None,
    resume_skills: Sequence[str] = (),
    role_topics: Sequence[str] = (),
) -> TranscriptionOutput:
    """Transcribe 16 kHz mono WAV via faster-whisper with domain vocabulary & Silero VAD."""
    cfg = settings or get_settings()
    t0 = time.perf_counter()
    model = _get_whisper_model(cfg.stt_model, cfg.stt_device, cfg.stt_compute)
    audio = _load_16khz_mono_float32(wav_path)

    initial_prompt, hotwords = build_stt_domain_prompt(
        resume_skills=resume_skills,
        role_topics=role_topics,
        custom_prompt=cfg.stt_initial_prompt,
    )
    lang_arg = (cfg.stt_language or "").strip() or None
    transcribe_kwargs: dict[str, Any] = {
        "language": lang_arg,
        "beam_size": cfg.stt_beam_size,
        "condition_on_previous_text": False,
        "word_timestamps": True,
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": 400},
    }
    if initial_prompt:
        transcribe_kwargs["initial_prompt"] = initial_prompt
    if hotwords:
        transcribe_kwargs["hotwords"] = hotwords

    try:
        accepted = set(inspect.signature(model.transcribe).parameters)
        if not any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in inspect.signature(model.transcribe).parameters.values()
        ):
            transcribe_kwargs = {k: v for k, v in transcribe_kwargs.items() if k in accepted}
    except (TypeError, ValueError):
        pass

    segments_gen, info = model.transcribe(audio, **transcribe_kwargs)

    text_parts: list[str] = []
    words: list[WordTiming] = []
    speech_segments: list[tuple[float, float]] = []

    for seg in segments_gen:
        seg_text = (seg.text or "").strip()
        if seg_text:
            text_parts.append(seg_text)
        speech_segments.append((float(seg.start), float(seg.end)))
        if getattr(seg, "words", None):
            for w in seg.words:
                w_text = (w.word or "").strip()
                if w_text:
                    words.append(WordTiming(word=w_text, start=float(w.start), end=float(w.end)))

    if not speech_segments:
        speech_segments = _silero_speech_segments(wav_path)

    elapsed = max(time.perf_counter() - t0, 0.001)
    rtf = round(elapsed / max(duration_s, 0.1), 4)
    lang = str(getattr(info, "language", "en") or "en")

    return TranscriptionOutput(
        text=" ".join(text_parts).strip(),
        language=lang,
        duration_s=duration_s,
        words=words,
        speech_segments=speech_segments,
        engine=f"faster-whisper-{cfg.stt_model}-{cfg.stt_compute}",
        real_time_factor=rtf,
    )


def compute_metrics_from_transcription(tx: TranscriptionOutput) -> DeliveryMetrics:
    """Compute pauses > 2.0s, speaking time (excluding pauses > 0.7s), and confidence score."""
    long_pauses = 0
    long_pause_sum_s = 0.0

    timeline: list[tuple[float, float]] = (
        [(w.start, w.end) for w in tx.words] if tx.words else list(tx.speech_segments)
    )
    for prev, curr in zip(timeline, timeline[1:], strict=False):
        gap = max(0.0, curr[0] - prev[1])
        if gap > 0.7:
            long_pause_sum_s += gap
        if gap > 2.0:
            long_pauses += 1

    first_word_s = timeline[0][0] if timeline else 0.0
    speaking_duration_s = max(1.0, tx.duration_s - long_pause_sum_s)

    return compute_delivery_metrics(
        text=tx.text,
        duration_s=tx.duration_s,
        long_pauses=long_pauses,
        latency_s=round(first_word_s, 2),
        speaking_duration_s=speaking_duration_s,
        include_confidence=True,
    )
