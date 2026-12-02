"""WebRTC utterance bridge into the authenticated transcription API."""

import asyncio
import io
import json
import wave
from datetime import timedelta

import httpx
import numpy as np
from livekit import api, rtc

from app.config import Settings, is_safe_local_or_private_host


def room_token(settings: Settings, room: str, identity: str, *, worker: bool = False) -> str:
    return (api.AccessToken(settings.livekit_api_key, settings.livekit_api_secret)
            .with_identity(identity).with_ttl(timedelta(minutes=15))
            .with_grants(api.VideoGrants(room_join=True, room=room, can_publish=not worker,
                                        can_publish_data=worker, can_subscribe=worker,
                                        can_publish_sources=[] if worker else ["microphone"]))
            .to_jwt())


class UtteranceBuffer:
    """Bounded PCM endpointing with 200ms pre-roll and 1.2s thinking pause."""

    def __init__(self) -> None:
        self.audio = bytearray()
        self.preroll = bytearray()
        self.silence = 0
        self.voiced = 0

    def push(self, frame: bytes) -> tuple[bool, bytes | None]:
        samples = np.frombuffer(frame, dtype="<i2").astype(np.float32)
        speech = bool(samples.size and np.sqrt(np.mean(samples * samples)) > 350)
        started = speech and not self.audio
        if started:
            self.audio.extend(self.preroll)
        if not self.audio and not speech:
            self.preroll.extend(frame)
            self.preroll = self.preroll[-6400:]
            return False, None
        self.audio.extend(frame)
        self.voiced += len(frame) if speech else 0
        self.silence = 0 if speech else self.silence + len(frame)
        if self.silence >= 38400 or len(self.audio) >= 32000 * 175:
            payload = bytes(self.audio) if self.voiced >= 9600 else None
            self.audio.clear()
            self.silence = self.voiced = 0
            return started, payload
        return started, None


async def bridge_utterance(
    settings: Settings, interview_id: str, question_id: str, identity: str, bearer: str,
    ready: asyncio.Future,
) -> None:
    from urllib.parse import urlparse

    if not is_safe_local_or_private_host(urlparse(settings.voice_api_url).hostname or ""):
        raise ValueError("VOICE_API_URL must point to the local/private API")
    room = rtc.Room()
    tasks: set[asyncio.Task] = set()
    closed = asyncio.Event()

    async def send(kind: str, **payload) -> None:
        await room.local_participant.publish_data(
            json.dumps({"kind": kind, "question_id": question_id, **payload}),
            reliable=True, topic="interviewx",
        )

    async def consume(track) -> None:
        buffer = UtteranceBuffer()
        stream = rtc.AudioStream(track, sample_rate=16000, num_channels=1, capacity=100)
        try:
            async for event in stream:
                started, pcm = buffer.push(bytes(event.frame.data))
                if started:
                    await send("listening")
                if pcm is None:
                    continue
                await send("transcribing")
                output = io.BytesIO()
                with wave.open(output, "wb") as wav:
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(16000)
                    wav.writeframes(pcm)
                async with httpx.AsyncClient(timeout=90) as client:
                    response = await client.post(
                        f"{settings.voice_api_url}/api/v1/interviews/{interview_id}/audio",
                        headers={"Authorization": bearer}, data={"question_id": question_id},
                        files={"file": ("utterance.wav", output.getvalue(), "audio/wav")},
                    )
                if response.is_success:
                    await send("transcript", result=response.json())
                else:
                    await send("error", message="Speech processing paused. Use recorded voice or type your answer.")
                # One utterance per question connection; candidate must confirm text.
                return
        except asyncio.CancelledError:
            raise
        except Exception:
            await send("error", message="Voice connection interrupted. Your submitted answers are saved.")
        finally:
            await stream.aclose()

    @room.on("track_subscribed")
    def subscribed(track, publication, participant):
        if participant.identity == identity and track.kind == rtc.TrackKind.KIND_AUDIO:
            task = asyncio.create_task(consume(track))
            tasks.add(task)
            task.add_done_callback(tasks.discard)

    @room.on("participant_disconnected")
    def participant_left(participant):
        if participant.identity == identity:
            closed.set()

    try:
        await room.connect(settings.livekit_url, room_token(
            settings, f"ix-{interview_id}", f"bridge-{question_id}", worker=True,
        ))
        ready.set_result(True)
        await asyncio.wait_for(closed.wait(), timeout=600)
    finally:
        if not ready.done():
            ready.set_exception(RuntimeError("LiveKit server unavailable"))
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await room.disconnect()
