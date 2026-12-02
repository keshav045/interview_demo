import { FormEvent, useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { useNavigate, useParams } from "react-router-dom";
import { api, type AnswerSubmitResponse, type AudioTranscriptResponse, type QuestionOut } from "../api/client";
import { Room, RoomEvent } from "livekit-client";
import { ErrorBanner } from "../components/ErrorBanner";

export function InterviewRoomPage() {
  const { interviewId = "" } = useParams();
  const navigate = useNavigate();

  const statusQuery = useQuery({
    queryKey: ["interview", interviewId],
    queryFn: () => api.getInterview(interviewId),
    enabled: Boolean(interviewId),
  });
  const privacyQuery = useQuery({
    queryKey: ["privacy-info"],
    queryFn: () => api.getPrivacyInfo(),
    staleTime: 60_000,
  });

  const [currentQuestion, setCurrentQuestion] = useState<QuestionOut | null>(null);
  const [askedCount, setAskedCount] = useState<number>(1);
  const [totalCount, setTotalCount] = useState<number>(3);
  const [answerText, setAnswerText] = useState("");
  const [questionElapsedS, setQuestionElapsedS] = useState<number>(0);
  const [submitting, setSubmitting] = useState(false);
  const [finishing, setFinishing] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [liveFeedback, setLiveFeedback] = useState<AnswerSubmitResponse["feedback"]>(null);
  const [preparingNext, setPreparingNext] = useState(false);
  const [realtimeState, setRealtimeState] = useState("");
  const realtimeRoom = useRef<Room | null>(null);

  useEffect(() => () => { void realtimeRoom.current?.disconnect(); realtimeRoom.current = null; setRealtimeState(""); }, [currentQuestion?.id]);

  async function connectRealtime() {
    if (!currentQuestion) return;
    setError(null);
    setRealtimeState("Connecting…");
    try {
      const connection = await api.connectVoice(interviewId);
      const room = new Room({ audioCaptureDefaults: { echoCancellation: true, noiseSuppression: true, channelCount: 1 } });
      realtimeRoom.current = room;
      room.on(RoomEvent.DataReceived, (bytes, participant, _kind, topic) => {
        if (topic !== "interviewx" || participant?.identity !== connection.worker_identity) return;
        try {
          const message = JSON.parse(new TextDecoder().decode(bytes)) as {
            kind: string; question_id: string; result?: AudioTranscriptResponse; message?: string;
          };
          if (message.question_id !== connection.question_id) return;
          if (message.kind === "listening") {
            window.speechSynthesis?.cancel(); audioElRef.current?.pause(); setRealtimeState("Listening…");
          } else if (message.kind === "transcribing") setRealtimeState("Transcribing…");
          else if (message.kind === "transcript" && message.result) {
            const result = message.result;
            if (!result.fallback_to_text) setAnswerText(result.transcript);
            setVoiceMessage(result.message || "Review the transcript, then submit your answer.");
            setRealtimeState(""); void room.disconnect(); realtimeRoom.current = null;
          } else if (message.kind === "error") {
            setVoiceMessage(message.message || "Voice unavailable. Use recorded voice or text.");
            setRealtimeState(""); void room.disconnect(); realtimeRoom.current = null;
          }
        } catch { setVoiceMessage("Voice message could not be read. Reconnect or use recorded voice."); }
      });
      room.on(RoomEvent.Disconnected, () => setRealtimeState(""));
      room.on(RoomEvent.Reconnecting, () => setRealtimeState("Reconnecting…"));
      await room.connect(connection.url, connection.token);
      await room.localParticipant.setMicrophoneEnabled(true);
      setRealtimeState("Listening — pause briefly when finished");
    } catch (err) {
      await realtimeRoom.current?.disconnect(); realtimeRoom.current = null;
      setRealtimeState(""); setError(err);
    }
  }

  // Voice capture and TTS state
  const [recording, setRecording] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [keepAudio, setKeepAudio] = useState(false);
  const [voiceMessage, setVoiceMessage] = useState("");
  const [ttsNotice, setTtsNotice] = useState("");
  const [captionsText, setCaptionsText] = useState("");
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const audioElRef = useRef<HTMLAudioElement | null>(null);
  const audioUrlRef = useRef<string | null>(null);
  const speechRecRef = useRef<{ stop: () => void } | null>(null);
  const isBrowserStt = privacyQuery.data?.stt_provider === "browser";

  useEffect(() => {
    const iv = statusQuery.data;
    if (!iv) return;
    if (iv.status === "scoring" || iv.status === "done" || iv.status === "failed") {
      navigate(`/processing/${iv.interview_id}`, { replace: true });
      return;
    }
    setCurrentQuestion(iv.current_question || null);
    setAskedCount(iv.progress.asked);
    setTotalCount(iv.progress.total);
    setPreparingNext(iv.status === "active" && !iv.current_question);
    if (iv.current_question?.id !== currentQuestion?.id) setQuestionElapsedS(0);
  }, [statusQuery.data, navigate]);

  useEffect(() => {
    if (!preparingNext) return;
    const timer = window.setInterval(() => void statusQuery.refetch(), 1000);
    return () => window.clearInterval(timer);
  }, [preparingNext, statusQuery.refetch]);

  useEffect(() => {
    const timer = window.setInterval(() => {
      setQuestionElapsedS((prev) => prev + 1);
    }, 1000);
    return () => window.clearInterval(timer);
  }, [currentQuestion?.id]);

  useEffect(() => {
    const info = privacyQuery.data;
    if (info && info.tts_engine === "piper" && !info.piper_available) {
      setTtsNotice(info.tts_notice);
    }
  }, [privacyQuery.data]);

  useEffect(() => {
    return () => {
      if (audioElRef.current) {
        audioElRef.current.pause();
        audioElRef.current = null;
      }
      if (audioUrlRef.current) {
        URL.revokeObjectURL(audioUrlRef.current);
        audioUrlRef.current = null;
      }
    };
  }, []);

  function speakViaBrowser(text: string) {
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      utter.rate = 1.0;
      window.speechSynthesis.speak(utter);
    }
  }

  async function handleSpeakQuestion() {
    if (!currentQuestion) return;
    setCaptionsText(currentQuestion.text);
    if (audioElRef.current) {
      audioElRef.current.pause();
      audioElRef.current = null;
    }
    if (audioUrlRef.current) {
      URL.revokeObjectURL(audioUrlRef.current);
      audioUrlRef.current = null;
    }

    if (["piper", "groq", "deepgram"].includes(privacyQuery.data?.tts_engine || "")) {
      try {
        const res = await api.fetchQuestionAudio(interviewId, currentQuestion.id);
        if (res.ok) {
          const url = URL.createObjectURL(res.blob);
          audioUrlRef.current = url;
          const audio = new Audio(url);
          audioElRef.current = audio;
          setTtsNotice("Playing question audio.");
          audio.onended = () => {
            if (audioUrlRef.current === url) {
              URL.revokeObjectURL(url);
              audioUrlRef.current = null;
            }
          };
          await audio.play();
          return;
        }
        setTtsNotice(res.message);
      } catch {
        setTtsNotice("Piper local TTS is not installed or unavailable; using browser SpeechSynthesis fallback.");
      }
    }
    speakViaBrowser(currentQuestion.text);
  }

  async function handleStartRecording() {
    if (!currentQuestion) return;
    setError(null);
    setVoiceMessage("");
    window.speechSynthesis?.cancel();
    audioElRef.current?.pause();
    if (isBrowserStt) {
      type BrowserSpeechRecognition = {
        lang: string;
        interimResults: boolean;
        continuous: boolean;
        onresult: ((evt: { results: ArrayLike<{ isFinal: boolean; 0: { transcript: string } }> }) => void) | null;
        onerror: (() => void) | null;
        onend: (() => void) | null;
        start: () => void;
        stop: () => void;
      };
      const win = window as unknown as {
        SpeechRecognition?: new () => BrowserSpeechRecognition;
        webkitSpeechRecognition?: new () => BrowserSpeechRecognition;
      };
      const RecognitionCtor = win.SpeechRecognition || win.webkitSpeechRecognition;
      if (!RecognitionCtor) {
        setVoiceMessage("Browser speech recognition is unavailable here; type your answer below.");
        return;
      }
      const recognition = new RecognitionCtor();
      recognition.lang = "en-US";
      recognition.interimResults = true;
      recognition.continuous = true;
      const baseText = answerText.trim();
      recognition.onresult = (evt) => {
        const spoken = Array.from({ length: evt.results.length }, (_, idx) => evt.results[idx][0].transcript)
          .join(" ")
          .trim();
        setAnswerText(baseText ? `${baseText} ${spoken}` : spoken);
      };
      recognition.onerror = () => {
        setRecording(false);
        setVoiceMessage("Browser dictation could not capture audio; type your answer below.");
      };
      recognition.onend = () => {
        speechRecRef.current = null;
        setRecording(false);
      };
      speechRecRef.current = recognition;
      recognition.start();
      setRecording(true);
      setVoiceMessage("Listening in browser... Click Stop Recording when finished and review the transcript.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 } });
      const recorder = new MediaRecorder(stream);
      chunksRef.current = [];
      recorder.ondataavailable = (evt) => {
        if (evt.data.size > 0) chunksRef.current.push(evt.data);
      };
      recorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(chunksRef.current, { type: "audio/webm" });
        setTranscribing(true);
        try {
          const tx = await api.uploadAudio(interviewId, currentQuestion.id, blob, keepAudio);
          if (tx.fallback_to_text) {
            setVoiceMessage(tx.message || "Local STT unavailable; please type your answer instead.");
          } else {
            setAnswerText(tx.transcript);
            const wpm = tx.delivery_metrics ? Math.round(tx.delivery_metrics.words_per_minute) : 0;
            setVoiceMessage(
              tx.requires_confirmation
                ? "Speech recognition was uncertain. Please correct any technical terms before confirming your answer."
                : `Transcript ready (${wpm} WPM). Review or correct the text below before submitting.`
            );
          }
        } catch (err) {
          setError(err);
        } finally {
          setTranscribing(false);
        }
      };
      mediaRecorderRef.current = recorder;
      recorder.start();
      setRecording(true);
    } catch {
      setVoiceMessage("Microphone permission unavailable; type your answer directly below.");
    }
  }

  function handleStopRecording() {
    if (speechRecRef.current && recording) {
      speechRecRef.current.stop();
      setRecording(false);
      return;
    }
    if (mediaRecorderRef.current && recording) {
      mediaRecorderRef.current.stop();
      setRecording(false);
    }
  }

  async function handleSubmitAnswer(evt: FormEvent) {
    evt.preventDefault();
    if (!currentQuestion || !answerText.trim()) return;
    setSubmitting(true);
    setError(null);
    setLiveFeedback(null);
    try {
      const res = await api.submitAnswer(interviewId, {
        question_id: currentQuestion.id,
        text: answerText.trim(),
        duration_s: Math.min(300, Math.max(1, questionElapsedS)),
      });
      setAskedCount(res.progress.asked);
      setTotalCount(res.progress.total);
      if (res.feedback) {
        setLiveFeedback(res.feedback);
      }
      if (res.done || !res.next_question) {
        if (res.done) {
          navigate(`/processing/${interviewId}`);
          return;
        }
        setCurrentQuestion(null);
        setAnswerText("");
        setVoiceMessage("");
        setPreparingNext(true);
        void statusQuery.refetch();
        return;
      }
      setCurrentQuestion(res.next_question);
      setAnswerText("");
      setQuestionElapsedS(0);
      setVoiceMessage("");
      setCaptionsText("");
    } catch (err) {
      setError(err);
    } finally {
      setSubmitting(false);
    }
  }

  async function handleFinishEarly() {
    setFinishing(true);
    setError(null);
    try {
      await api.finishInterview(interviewId);
      navigate(`/processing/${interviewId}`);
    } catch (err) {
      setError(err);
    } finally {
      setFinishing(false);
    }
  }

  const progressPct = totalCount > 0 ? Math.min(100, Math.round((askedCount / totalCount) * 100)) : 0;
  const mins = String(Math.floor(questionElapsedS / 60)).padStart(2, "0");
  const secs = String(questionElapsedS % 60).padStart(2, "0");
  const wordCount = answerText.trim() ? answerText.trim().split(/\s+/).length : 0;

  return (
    <div>
      <div className="row-between" style={{ marginBottom: "0.75rem" }}>
        <div>
          <h1 style={{ margin: 0, fontSize: "1.45rem" }}>Interview Session</h1>
          {statusQuery.data ? (
            <p className="muted" style={{ margin: "0.2rem 0 0" }}>
              Role: {statusQuery.data.role} ({statusQuery.data.level}) | Mode: {statusQuery.data.mode}
            </p>
          ) : null}
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: "0.75rem" }}>
          <span className="badge badge-info" aria-live="off">
            Timer: {mins}:{secs}
          </span>
          <button
            type="button"
            className="btn btn-danger btn-sm"
            onClick={handleFinishEarly}
            disabled={finishing || submitting}
          >
            {finishing ? "Finishing..." : "End Interview"}
          </button>
        </div>
      </div>

      <div className="card" style={{ padding: "0.9rem 1.1rem" }}>
        <div className="row-between" style={{ marginBottom: "0.4rem" }}>
          <strong>
            Question {askedCount} of {totalCount}
          </strong>
          <span className="muted">{progressPct}%</span>
        </div>
        <div className="progress-track" role="progressbar" aria-valuenow={progressPct} aria-valuemin={0} aria-valuemax={100}>
          <div className="progress-fill" style={{ width: `${progressPct}%` }} />
        </div>
      </div>

      <ErrorBanner error={error || statusQuery.error} />

      {statusQuery.isLoading ? (
        <div className="card" role="status">
          Loading interview session...
        </div>
      ) : null}

      {preparingNext && !currentQuestion ? (
        <div className="card" role="status">
          <strong>Preparing your next question…</strong>
          <p className="muted" style={{ marginBottom: 0 }}>
            {statusQuery.data?.preparation_message || "Your answer is saved. Preparing a focused follow-up or the next core question."}
          </p>
        </div>
      ) : null}

      {liveFeedback ? (
        <div className="banner banner-info" role="status">
          <strong>Live Feedback: </strong>
          Clarity {liveFeedback.clarity}/5 | Depth {liveFeedback.depth}/5 | Relevance{" "}
          {liveFeedback.relevance}/5
        </div>
      ) : null}

      {currentQuestion ? (
        <section className="card" aria-labelledby="active-question-title">
          <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap", marginBottom: "0.75rem" }}>
            <span className="badge badge-info">{currentQuestion.type}</span>
            <span className="badge badge-success">{currentQuestion.competency}</span>
            <span className="badge badge-warning">{currentQuestion.difficulty}</span>
            {currentQuestion.resume_ref ? (
              <span className="badge badge-info">Ref: {currentQuestion.resume_ref}</span>
            ) : null}
          </div>

          <h2 id="active-question-title" style={{ marginTop: 0, fontSize: "1.25rem" }}>
            {currentQuestion.text}
          </h2>

          <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", marginBottom: "0.75rem" }}>
            {privacyQuery.data?.livekit_enabled ? (
              <button type="button" className="btn btn-secondary btn-sm" disabled={recording || transcribing || submitting}
                onClick={() => { if (realtimeRoom.current) { void realtimeRoom.current.disconnect(); realtimeRoom.current = null; setRealtimeState(""); } else void connectRealtime(); }}>
                {realtimeState ? "Disconnect Live Voice" : "Connect Live Voice"}
              </button>
            ) : null}
            <button type="button" className="btn btn-secondary btn-sm" onClick={handleSpeakQuestion}>
              Read Question Aloud
            </button>
            {!recording ? (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={handleStartRecording}
                disabled={transcribing || submitting || Boolean(realtimeState)}
              >
                {transcribing
                  ? "Transcribing..."
                  : isBrowserStt
                    ? "Dictate Voice Answer"
                    : "Record Voice Answer"}
              </button>
            ) : (
              <button type="button" className="btn btn-danger btn-sm" onClick={handleStopRecording}>
                Stop Recording
              </button>
            )}
          </div>
          {realtimeState ? <p role="status">{realtimeState}</p> : null}

          {captionsText ? (
            <div className="captions-box" role="region" aria-label="Audio captions" aria-live="polite">
              <strong>Audio Caption: </strong>
              {captionsText}
            </div>
          ) : null}

          {ttsNotice ? (
            <div className="banner banner-info" style={{ marginTop: "0.5rem" }} role="status">
              {ttsNotice}
            </div>
          ) : null}

          {statusQuery.data?.mode === "voice" || recording || voiceMessage ? (
            <div style={{ margin: "0.65rem 0" }}>
              <label style={{ display: "inline-flex", alignItems: "center", gap: "0.45rem", fontSize: "0.88rem" }}>
                <input
                  type="checkbox"
                  checked={keepAudio}
                  onChange={(e) => setKeepAudio(e.target.checked)}
                />
                <span>Opt in to retain raw audio recording (deleted immediately by default)</span>
              </label>
              {voiceMessage ? (
                <div className="banner banner-info" style={{ marginTop: "0.5rem" }} role="status">
                  {voiceMessage}
                </div>
              ) : null}
            </div>
          ) : null}

          <form onSubmit={handleSubmitAnswer} style={{ marginTop: "1rem" }}>
            <div className="field">
              <label htmlFor="answer-textarea">
                Your Answer ({wordCount} words - aim for concrete trade-offs and metrics)
              </label>
              <textarea
                id="answer-textarea"
                className="textarea"
                style={{ minHeight: "155px" }}
                value={answerText}
                onChange={(e) => setAnswerText(e.target.value)}
                maxLength={2000}
                placeholder="Write or confirm your spoken transcript here..."
                required
              />
            </div>
            <button
              type="submit"
              className="btn btn-primary"
              disabled={submitting || transcribing || recording || Boolean(realtimeState) || !answerText.trim()}
            >
              {submitting ? "Evaluating and Advancing..." : "Submit Answer"}
            </button>
          </form>
        </section>
      ) : null}
    </div>
  );
}
