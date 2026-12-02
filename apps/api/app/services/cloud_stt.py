"""Groq Whisper transcription with selective accuracy verification."""

import math
import time
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx

from app.config import Settings
from app.services.stt import (
    TranscriptionOutput,
    WordTiming,
    _clean_vocab_term,
    build_stt_domain_prompt,
)

GROQ_TRANSCRIPTIONS_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
DEEPGRAM_LISTEN_URL = "https://api.deepgram.com/v1/listen"
DEFAULT_FAST_MODEL = "whisper-large-v3-turbo"
DEFAULT_VERIFY_MODEL = "whisper-large-v3"
DEFAULT_DEEPGRAM_STT_MODEL = "nova-3"


class CloudSTTError(Exception):
    """Base error for cloud speech transcription."""


class CloudSTTQuotaError(CloudSTTError):
    """The speech provider quota is exhausted until a later retry."""

    def __init__(self, message: str, retry_after_s: float) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class CloudSTTUnavailableError(CloudSTTError):
    """The speech provider is temporarily unreachable or returned a server error."""


class CloudSTTProviderError(CloudSTTError):
    """The speech provider rejected a request or returned an invalid payload."""


def _finite_float(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _parse_retry_after(value: str | None) -> float:
    parsed = _finite_float(value)
    return max(1.0, parsed) if parsed is not None else 60.0


def _quality_metadata(
    payload: dict[str, Any],
    *,
    logprob_threshold: float,
    no_speech_threshold: float,
    compression_ratio_threshold: float,
) -> tuple[tuple[str, ...], float | None, float | None]:
    segments = payload.get("segments")
    segment_rows = segments if isinstance(segments, list) else []
    logprobs: list[float] = []
    no_speech_values: list[float] = []
    compression_values: list[float] = []
    for segment in segment_rows:
        if not isinstance(segment, dict):
            continue
        avg_logprob = _finite_float(segment.get("avg_logprob"))
        no_speech_prob = _finite_float(segment.get("no_speech_prob"))
        compression_ratio = _finite_float(segment.get("compression_ratio"))
        if avg_logprob is not None:
            logprobs.append(avg_logprob)
        if no_speech_prob is not None:
            no_speech_values.append(no_speech_prob)
        if compression_ratio is not None:
            compression_values.append(compression_ratio)

    flags: list[str] = []
    text = str(payload.get("text") or "").strip()
    if not text:
        flags.append("empty_transcript")
    if logprobs and min(logprobs) < logprob_threshold:
        flags.append("low_logprob")
    if no_speech_values and max(no_speech_values) > no_speech_threshold:
        flags.append("high_no_speech")
    if compression_values and max(compression_values) > compression_ratio_threshold:
        flags.append("unusual_compression")

    mean_logprob = sum(logprobs) / len(logprobs) if logprobs else None
    max_no_speech = max(no_speech_values) if no_speech_values else None
    return tuple(flags), mean_logprob, max_no_speech


def _timings(payload: dict[str, Any]) -> tuple[list[WordTiming], list[tuple[float, float]]]:
    words: list[WordTiming] = []
    raw_words = payload.get("words")
    if isinstance(raw_words, list):
        for item in raw_words:
            if not isinstance(item, dict):
                continue
            word = str(item.get("word") or "").strip()
            start = _finite_float(item.get("start"))
            end = _finite_float(item.get("end"))
            if word and start is not None and end is not None:
                words.append(WordTiming(word=word, start=start, end=end))

    speech_segments: list[tuple[float, float]] = []
    raw_segments = payload.get("segments")
    if isinstance(raw_segments, list):
        for item in raw_segments:
            if not isinstance(item, dict):
                continue
            start = _finite_float(item.get("start"))
            end = _finite_float(item.get("end"))
            if start is not None and end is not None:
                speech_segments.append((start, end))
    return words, speech_segments


def _transcripts_disagree(first: str, second: str) -> bool:
    first_tokens = {token for token in first.lower().split() if token}
    second_tokens = {token for token in second.lower().split() if token}
    if not first_tokens or not second_tokens:
        return first_tokens != second_tokens
    similarity = len(first_tokens & second_tokens) / len(first_tokens | second_tokens)
    return similarity < 0.75


class GroqWhisperProvider:
    """Call Groq Whisper and re-run uncertain utterances with Large V3."""

    def __init__(
        self,
        api_key: str,
        *,
        endpoint: str = GROQ_TRANSCRIPTIONS_URL,
        timeout_s: float = 45.0,
        client: httpx.Client | None = None,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if not api_key.strip():
            raise ValueError("GROQ_API_KEY is required for Groq speech-to-text")
        self.api_key = api_key.strip()
        self.endpoint = endpoint
        self.timeout_s = timeout_s
        self.client = client
        self.time_fn = time_fn
        self.cooldown_until = 0.0

    def _request(
        self,
        wav_path: Path,
        *,
        model: str,
        language: str,
        prompt: str,
    ) -> dict[str, Any]:
        remaining = self.cooldown_until - self.time_fn()
        if remaining > 0:
            raise CloudSTTQuotaError(
                "Groq speech quota is cooling down. Try again later.", remaining
            )

        data: dict[str, Any] = {
            "model": model,
            "response_format": "verbose_json",
            "temperature": "0",
            "timestamp_granularities[]": ["segment", "word"],
        }
        if language.strip():
            data["language"] = language.strip()
        if prompt.strip():
            data["prompt"] = prompt.strip()

        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            with wav_path.open("rb") as audio:
                files = {"file": (wav_path.name, audio, "audio/wav")}
                if self.client is not None:
                    response = self.client.post(
                        self.endpoint,
                        headers=headers,
                        data=data,
                        files=files,
                        timeout=self.timeout_s,
                    )
                else:
                    with httpx.Client(timeout=self.timeout_s) as client:
                        response = client.post(
                            self.endpoint, headers=headers, data=data, files=files
                        )
        except httpx.TimeoutException as exc:
            raise CloudSTTUnavailableError("Groq speech transcription timed out") from exc
        except httpx.HTTPError as exc:
            raise CloudSTTUnavailableError("Groq speech transcription transport failed") from exc

        if response.status_code == 429:
            retry_after_s = _parse_retry_after(response.headers.get("Retry-After"))
            self.cooldown_until = self.time_fn() + retry_after_s
            raise CloudSTTQuotaError("Groq speech quota is exhausted", retry_after_s)
        if response.status_code >= 500:
            raise CloudSTTUnavailableError(
                f"Groq speech service returned HTTP {response.status_code}"
            )
        if not response.is_success:
            raise CloudSTTProviderError(
                f"Groq speech request was rejected with HTTP {response.status_code}"
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise CloudSTTProviderError("Groq speech response was not valid JSON") from exc
        if not isinstance(payload, dict):
            raise CloudSTTProviderError("Groq speech response had an invalid shape")
        return payload

    def transcribe(
        self,
        wav_path: Path,
        duration_s: float,
        *,
        resume_skills: Sequence[str] = (),
        role_topics: Sequence[str] = (),
        custom_prompt: str = "",
        language: str = "",
        fast_model: str = DEFAULT_FAST_MODEL,
        verify_model: str = DEFAULT_VERIFY_MODEL,
        verify_uncertain: bool = True,
        logprob_threshold: float = -0.5,
        no_speech_threshold: float = 0.5,
        compression_ratio_threshold: float = 2.4,
        quota_settings: Settings | None = None,
    ) -> TranscriptionOutput:
        """Transcribe once with Turbo and selectively verify uncertain audio with Large V3."""
        started = time.perf_counter()
        def request(model: str, language: str, prompt: str) -> dict[str, Any]:
            if quota_settings is None:
                return self._request(wav_path, model=model, language=language, prompt=prompt)
            from app.services.provider_meter import metered_speech_call
            return metered_speech_call(
                quota_settings, model, duration_s,
                lambda: self._request(wav_path, model=model, language=language, prompt=prompt),
            )
        prompt, _ = build_stt_domain_prompt(resume_skills, role_topics, custom_prompt)
        first = request(fast_model, language, prompt)
        first_text = str(first.get("text") or "").strip()
        flags, avg_logprob, no_speech_prob = _quality_metadata(
            first,
            logprob_threshold=logprob_threshold,
            no_speech_threshold=no_speech_threshold,
            compression_ratio_threshold=compression_ratio_threshold,
        )

        selected = first
        confirmed_text = first_text
        verification_used = bool(flags and verify_uncertain and verify_model.strip())
        requires_confirmation = bool(flags)
        if verification_used:
            verified = request(verify_model, language, prompt)
            verified_text = str(verified.get("text") or "").strip()
            if verified_text:
                selected = verified
                confirmed_text = verified_text
            verify_flags, _, _ = _quality_metadata(
                verified, logprob_threshold=logprob_threshold,
                no_speech_threshold=no_speech_threshold,
                compression_ratio_threshold=compression_ratio_threshold,
            )
            requires_confirmation = bool(verify_flags) or _transcripts_disagree(first_text, confirmed_text)

        words, speech_segments = _timings(selected)
        elapsed_s = max(time.perf_counter() - started, 0.001)
        detected_language = str(selected.get("language") or language or "en")
        return TranscriptionOutput(
            text=confirmed_text,
            language=detected_language,
            duration_s=duration_s,
            words=words,
            speech_segments=speech_segments,
            engine=(
                f"groq-{verify_model}-verified"
                if verification_used
                else f"groq-{fast_model}"
            ),
            real_time_factor=round(elapsed_s / max(duration_s, 0.1), 4),
            raw_text=first_text,
            confirmed_text=confirmed_text,
            requires_confirmation=requires_confirmation,
            verification_used=verification_used,
            quality_flags=flags,
            avg_logprob=avg_logprob,
            no_speech_prob=no_speech_prob,
        )


@lru_cache(maxsize=8)
def get_groq_whisper_provider(
    api_key: str, endpoint: str = GROQ_TRANSCRIPTIONS_URL, timeout_s: float = 45.0
) -> GroqWhisperProvider:
    """Share provider cooldown state for one API process."""
    return GroqWhisperProvider(api_key, endpoint=endpoint, timeout_s=timeout_s)


class DeepgramSTTProvider:
    """Pre-recorded Deepgram Nova-3 transcription with smart formatting and PII-safe keyterms."""

    def __init__(
        self,
        api_key: str,
        *,
        endpoint: str = DEEPGRAM_LISTEN_URL,
        timeout_s: float = 45.0,
        client: httpx.Client | None = None,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if not api_key.strip():
            raise ValueError("DEEPGRAM_API_KEY is required for Deepgram speech-to-text")
        self.api_key = api_key.strip()
        self.endpoint = endpoint
        self.timeout_s = timeout_s
        self.client = client
        self.time_fn = time_fn
        self.cooldown_until = 0.0

    def _clean_terms(
        self, resume_skills: Sequence[str], role_topics: Sequence[str], *, limit: int = 25
    ) -> list[str]:
        terms: list[str] = []
        seen: set[str] = set()
        for raw in [*resume_skills, *role_topics]:
            cleaned = _clean_vocab_term(raw)
            if not cleaned:
                continue
            low = cleaned.lower()
            if low in seen:
                continue
            seen.add(low)
            terms.append(cleaned)
            if len(terms) >= limit:
                break
        return terms

    def _request(
        self,
        wav_path: Path,
        *,
        model: str,
        language: str,
        terms: Sequence[str],
    ) -> dict[str, Any]:
        remaining = self.cooldown_until - self.time_fn()
        if remaining > 0:
            raise CloudSTTQuotaError(
                "Deepgram speech quota is cooling down. Try again later.", remaining
            )

        params: list[tuple[str, str | int | float | bool | None]] = [
            ("model", model),
            ("smart_format", "true"),
            ("utterances", "true"),
            ("language", language.strip() or ("multi" if model.startswith("nova-3") else "en")),
        ]
        term_param = "keyterm" if model.startswith("nova-3") else "keywords"
        for term in terms:
            params.append((term_param, term))

        headers = {
            "Authorization": f"Token {self.api_key}",
            "Content-Type": "audio/wav",
        }
        audio_bytes = wav_path.read_bytes()
        try:
            if self.client is not None:
                response = self.client.post(
                    self.endpoint,
                    headers=headers,
                    params=params,
                    content=audio_bytes,
                    timeout=self.timeout_s,
                )
            else:
                with httpx.Client(timeout=self.timeout_s) as client:
                    response = client.post(
                        self.endpoint, headers=headers, params=params, content=audio_bytes
                    )
        except httpx.TimeoutException as exc:
            raise CloudSTTUnavailableError("Deepgram speech transcription timed out") from exc
        except httpx.HTTPError as exc:
            raise CloudSTTUnavailableError("Deepgram speech transcription transport failed") from exc

        if response.status_code == 429:
            retry_after_s = _parse_retry_after(response.headers.get("Retry-After"))
            self.cooldown_until = self.time_fn() + retry_after_s
            raise CloudSTTQuotaError("Deepgram speech quota is exhausted", retry_after_s)
        if response.status_code >= 500:
            raise CloudSTTUnavailableError(
                f"Deepgram speech service returned HTTP {response.status_code}"
            )
        if not response.is_success:
            raise CloudSTTProviderError(
                f"Deepgram speech request was rejected with HTTP {response.status_code}"
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise CloudSTTProviderError("Deepgram speech response was not valid JSON") from exc
        if not isinstance(payload, dict):
            raise CloudSTTProviderError("Deepgram speech response had an invalid shape")
        return payload

    def transcribe(
        self,
        wav_path: Path,
        duration_s: float,
        *,
        model: str = DEFAULT_DEEPGRAM_STT_MODEL,
        resume_skills: Sequence[str] = (),
        role_topics: Sequence[str] = (),
        language: str = "",
        confidence_threshold: float = 0.65,
        quota_settings: Settings | None = None,
    ) -> TranscriptionOutput:
        """Transcribe WAV via Deepgram REST /v1/listen and compute timings + quality flags."""
        started = time.perf_counter()
        terms = self._clean_terms(resume_skills, role_topics)

        def _dispatch() -> dict[str, Any]:
            return self._request(wav_path, model=model, language=language, terms=terms)

        if quota_settings is None:
            payload = _dispatch()
        else:
            from app.services.provider_meter import metered_speech_call
            from app.services.quota_jobs import QuotaPolicy

            payload = metered_speech_call(
                quota_settings,
                model,
                duration_s,
                _dispatch,
                provider="deepgram-speech",
                policies=[QuotaPolicy(60, 60, 14400), QuotaPolicy(86400, 5000, 86400)],
            )

        raw_results = payload.get("results")
        results: dict[str, Any] = raw_results if isinstance(raw_results, dict) else {}
        channels = results.get("channels") if isinstance(results.get("channels"), list) else []
        channel0 = channels[0] if channels and isinstance(channels[0], dict) else {}
        alts = channel0.get("alternatives") if isinstance(channel0.get("alternatives"), list) else []
        alt0 = alts[0] if alts and isinstance(alts[0], dict) else {}

        transcript = str(alt0.get("transcript") or "").strip()
        confidence = _finite_float(alt0.get("confidence"))
        words: list[WordTiming] = []
        raw_words = alt0.get("words")
        if isinstance(raw_words, list):
            for item in raw_words:
                if not isinstance(item, dict):
                    continue
                word_txt = str(item.get("punctuated_word") or item.get("word") or "").strip()
                start = _finite_float(item.get("start"))
                end = _finite_float(item.get("end"))
                if word_txt and start is not None and end is not None:
                    words.append(WordTiming(word=word_txt, start=start, end=end))

        speech_segments: list[tuple[float, float]] = []
        utterances = results.get("utterances")
        if isinstance(utterances, list):
            for utt in utterances:
                if not isinstance(utt, dict):
                    continue
                start = _finite_float(utt.get("start"))
                end = _finite_float(utt.get("end"))
                if start is not None and end is not None:
                    speech_segments.append((start, end))
        if not speech_segments and words:
            speech_segments = [(words[0].start, words[-1].end)]

        flags: list[str] = []
        if not transcript:
            flags.append("empty_transcript")
        if confidence is not None and confidence < confidence_threshold:
            flags.append("low_confidence")

        detected_lang = str(channel0.get("detected_language") or language or "en")
        elapsed_s = max(time.perf_counter() - started, 0.001)
        return TranscriptionOutput(
            text=transcript,
            language=detected_lang,
            duration_s=duration_s,
            words=words,
            speech_segments=speech_segments,
            engine=f"deepgram-{model}",
            real_time_factor=round(elapsed_s / max(duration_s, 0.1), 4),
            raw_text=transcript,
            confirmed_text=transcript,
            requires_confirmation=bool(flags),
            verification_used=False,
            quality_flags=tuple(flags),
            avg_logprob=None,
            no_speech_prob=None,
        )


@lru_cache(maxsize=8)
def get_deepgram_stt_provider(
    api_key: str, endpoint: str = DEEPGRAM_LISTEN_URL, timeout_s: float = 45.0
) -> DeepgramSTTProvider:
    """Share Deepgram cooldown state for one API process."""
    return DeepgramSTTProvider(api_key, endpoint=endpoint, timeout_s=timeout_s)
