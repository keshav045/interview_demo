"""Transcribe an explicitly supplied synthetic WAV using the configured Groq account."""

import json
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps/api"))

from app.config import Settings  # noqa: E402
from app.services.cloud_stt import get_groq_whisper_provider  # noqa: E402


def main() -> None:
    cfg = Settings()
    cfg.validate_online_llm()
    if cfg.privacy_mode != "cloud":
        raise RuntimeError("Cloud speech requires PRIVACY_MODE=cloud")
    path = Path(sys.argv[1]).resolve()
    with wave.open(str(path)) as wav:
        duration = wav.getnframes() / wav.getframerate()
    result = get_groq_whisper_provider(cfg.groq_api_key).transcribe(
        path, duration, resume_skills=["Python", "FastAPI", "PostgreSQL"],
        quota_settings=cfg,
    )
    print(json.dumps({"engine": result.engine, "transcript": result.text,
                      "requires_confirmation": result.requires_confirmation,
                      "real_time_factor": result.real_time_factor}))
    if not result.text:
        raise RuntimeError("Speech smoke returned an empty transcript")


if __name__ == "__main__":
    main()
