"""Exercise a real LiveKit microphone track and Groq STT using synthetic speech."""

import asyncio
import json
import sys
import tempfile
import wave
from pathlib import Path

import httpx
from livekit import rtc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "apps/api"))

from app.services.stt import convert_to_16khz_mono_wav  # noqa: E402
from scripts.smoke_online import build_anonymous_resume  # noqa: E402


async def run(path: Path) -> None:
    base = "http://127.0.0.1:8001"
    with httpx.Client(base_url=base, timeout=90) as client:
        ready = client.get("/readyz")
        ready.raise_for_status()
        guest = client.post("/api/v1/auth/guest")
        guest.raise_for_status()
        headers = {"Authorization": f"Bearer {guest.json()['access_token']}"}
        resume = client.post("/api/v1/resumes", headers=headers, data={"cloud_consent": "true"},
                             files={"file": ("synthetic.pdf", build_anonymous_resume(), "application/pdf")})
        resume.raise_for_status()
        interview = client.post("/api/v1/interviews", headers=headers, json={
            "resume_id": resume.json()["resume_id"], "role": "genai_engineer", "num_questions": 3,
            "mode": "voice", "level": "junior",
        })
        interview.raise_for_status()
        interview_id = interview.json()["interview_id"]
        room = rtc.Room()
        try:
            connection = client.post(f"/api/v1/interviews/{interview_id}/voice", headers=headers)
            connection.raise_for_status()
            credentials = connection.json()
            transcript = asyncio.get_running_loop().create_future()

            @room.on("data_received")
            def on_data(packet):
                if packet.topic != "interviewx" or not packet.participant or packet.participant.identity != credentials["worker_identity"]:
                    return
                payload = json.loads(packet.data)
                if payload.get("kind") in {"transcript", "error"} and not transcript.done():
                    transcript.set_result(payload)

            await room.connect(credentials["url"], credentials["token"])
            source = rtc.AudioSource(16000, 1)
            track = rtc.LocalAudioTrack.create_audio_track("synthetic-microphone", source)
            options = rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
            await room.local_participant.publish_track(track, options)
            await asyncio.sleep(1)
            with tempfile.TemporaryDirectory(prefix="ix-realtime-") as directory:
                converted = Path(directory) / "speech.wav"
                convert_to_16khz_mono_wav(path, converted)
                with wave.open(str(converted), "rb") as audio:
                    pcm = audio.readframes(audio.getnframes()) + b"\0\0" * 32000
                for start in range(0, len(pcm), 640):
                    chunk = pcm[start : start + 640].ljust(640, b"\0")
                    await source.capture_frame(rtc.AudioFrame(
                        data=chunk, sample_rate=16000, num_channels=1, samples_per_channel=320,
                    ))
                await source.wait_for_playout()
                payload = await asyncio.wait_for(transcript, timeout=60)
                if payload["kind"] != "transcript" or not payload["result"].get("transcript"):
                    raise RuntimeError("Real-time speech did not return a transcript")
                print(json.dumps({"transport": "livekit-webrtc", "engine": payload["result"]["stt_engine"],
                                  "transcript": payload["result"]["transcript"],
                                  "audio_retained": payload["result"]["audio_retained"]}))
            await source.aclose()
        finally:
            await room.disconnect()
            client.delete(f"/api/v1/interviews/{interview_id}", headers=headers)
            client.delete(f"/api/v1/resumes/{resume.json()['resume_id']}", headers=headers)
            client.delete("/api/v1/auth/account", headers=headers)


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(run(Path(sys.argv[1])), timeout=150))
