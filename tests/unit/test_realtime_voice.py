"""Transport token boundaries and bounded voice endpointing regressions."""

import jwt
import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings
from app.db.models import Interview, Question
from app.db.session import create_db_engine, create_session_factory
from app.main import create_app
from app.services.realtime_voice import UtteranceBuffer, room_token


def test_voice_tokens_are_room_scoped_and_microphone_only():
    cfg = Settings(_env_file=None, livekit_api_secret="test-voice-secret-with-32-characters")
    token = room_token(cfg, "ix-owned", "candidate-one")
    claims = jwt.decode(token, cfg.livekit_api_secret, algorithms=["HS256"], options={"verify_aud": False})
    assert claims["video"]["room"] == "ix-owned"
    assert claims["video"]["canPublishSources"] == ["microphone"]
    assert claims["video"]["canPublishData"] is False
    assert claims["exp"] - claims["nbf"] <= 901


def test_endpointing_discards_silence_and_returns_a_bounded_utterance():
    buffer = UtteranceBuffer()
    silence = b"\x00\x00" * 320
    for _ in range(100):
        assert buffer.push(silence) == (False, None)
    speech = np.full(320, 2000, dtype="<i2").tobytes()
    assert buffer.push(speech)[0]
    for _ in range(25):
        buffer.push(speech)
    result = None
    for _ in range(61):
        _, utterance = buffer.push(silence)
        if utterance:
            result = utterance
    assert result is not None and len(result) < 64000
    assert not buffer.audio


def test_voice_endpoint_blocks_other_owners_and_disabled_configuration(tmp_path):
    cfg = Settings(_env_file=None, database_url=f"sqlite:///{tmp_path / 'voice.db'}",
                   livekit_enabled=True, livekit_api_secret="test-voice-secret-with-32-characters")
    with TestClient(create_app(cfg)) as client:
        first = client.post("/api/v1/auth/guest").json()
        second = client.post("/api/v1/auth/guest").json()
        with create_session_factory(create_db_engine(cfg))() as db:
            identity = jwt.decode(first["access_token"], options={"verify_signature": False})["sub"]
            interview = Interview(user_id=identity, role="genai_engineer", level="junior", status="active",
                                  settings_json={"current_idx": 1})
            db.add(interview)
            db.flush()
            db.add(Question(interview_id=interview.id, idx=1, text="Explain RAG evaluation.", type="technical", competency="RAG"))
            db.commit()
            interview_id = interview.id
        path = f"/api/v1/interviews/{interview_id}/voice"
        assert client.post(path).status_code == 401
        assert client.post(path, headers={"Authorization": f"Bearer {second['access_token']}"}).status_code == 403
        cfg.livekit_enabled = False
        assert client.post(path, headers={"Authorization": f"Bearer {first['access_token']}"}).status_code == 503
