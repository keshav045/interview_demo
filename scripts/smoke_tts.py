"""Generate a single anonymous English greeting with free-tier Groq TTS."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps/api"))

from app.config import Settings  # noqa: E402
from app.services.tts import TTSUnavailableError, synthesize_question_audio  # noqa: E402

if __name__ == "__main__":
    cfg = Settings().model_copy(update={"tts_engine": "groq"})
    cfg.validate_online_llm()
    try:
        path, cached = synthesize_question_audio("Welcome to InterviewX. Take your time and explain your approach.", cfg)
    except TTSUnavailableError as exc:
        print(json.dumps({"engine": "groq-orpheus-english", "status": "unavailable", "message": str(exc)}))
        raise SystemExit(1) from exc
    print(json.dumps({"engine": "groq-orpheus-english", "cached": cached, "wav_bytes": path.stat().st_size}))
