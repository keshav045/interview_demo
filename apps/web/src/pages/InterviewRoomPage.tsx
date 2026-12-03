import { FormEvent, useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { useNavigate, useParams } from "react-router-dom";
import { api, type AnswerSubmitResponse, type AudioTranscriptResponse, type QuestionOut } from "../api/client";
import { Room, RoomEvent } from "livekit-client";
import { ErrorBanner } from "../components/ErrorBanner";
import { computeQuestionTimeLimitSeconds, formatTimerClock } from "../lib/voiceFlow";

type VoicePhase = "idle" | "speaking" | "listening" | "transcribing" | "submitting";
type SpeakOutcome = "done" | "cancelled" | "gesture-required";

type BrowserSpeechRecognition = {
  lang: string;
  interimResults: boolean;
  continuous: boolean;
  onresult: ((evt: { results: ArrayLike<{ isFinal: boolean; 0: { transcript: string } }> }) => void) | null;
  onerror: ((evt?: { error?: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
};

const VAD_RMS_THRESHOLD = 0.022;
const VAD_SILENCE_STOP_MS = 2600;
const BROWSER_STT_SILENCE_MS = 2800;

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
  const [allocatedS, setAllocatedS] = useState<number>(90);
  const [remainingS, setRemainingS] = useState<number>(90);
  const [submitting, setSubmitting] = useState(false);
  const [finishing, setFinishing] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [liveFeedback, setLiveFeedback] = useState<AnswerSubmitResponse["feedback"]>(null);
  const [preparingNext, setPreparingNext] = useState(false);
  const [realtimeState, setRealtimeState] = useState("");
  const realtimeRoom = useRef<Room | null>(null);

  // Voice capture, adaptive countdown, and TTS state
  const [autoVoiceEnabled, setAutoVoiceEnabled] = useState(true);
  const [voicePhase, setVoicePhase] = useState<VoicePhase>("idle");
  const [autoVoiceNeedsGesture, setAutoVoiceNeedsGesture] = useState(false);
  const [micLevel, setMicLevel] = useState(0);
  const [recording, setRecording] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [keepAudio, setKeepAudio] = useState(false);
  const [voiceMessage, setVoiceMessage] = useState("");
  const [ttsNotice, setTtsNotice] = useState("");
  const [captionsText, setCaptionsText] = useState("");

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const audioElRef = useRef<HTMLAudioElement | null>(null);
  const audioUrlRef = useRef<string | null>(null);
  const speechRecRef = useRef<BrowserSpeechRecognition | null>(null);
  const countdownTimerRef = useRef<number | null>(null);
  const vadTimerRef = useRef<number | null>(null);
  const speakCleanupRef = useRef<(() => void) | null>(null);

  const turnRunIdRef = useRef(0);
  const lastAutoStartedQIdRef = useRef<string | null>(null);
  const autoVoiceEnabledRef = useRef(autoVoiceEnabled);
  autoVoiceEnabledRef.current = autoVoiceEnabled;
  const autoSubmitOnStopRef = useRef(false);
  const remainingRef = useRef(90);
  const submittingRef = useRef(false);
  const browserTranscriptRef = useRef("");

  const isVoiceMode = statusQuery.data?.mode === "voice";
  const isBrowserStt = privacyQuery.data?.stt_provider === "browser";

  function clearListeningTimers() {
    if (countdownTimerRef.current !== null) {
      window.clearInterval(countdownTimerRef.current);
      countdownTimerRef.current = null;
    }
    if (vadTimerRef.current !== null) {
      window.clearInterval(vadTimerRef.current);
      vadTimerRef.current = null;
    }
  }

  function releaseMediaResources() {
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((t) => t.stop());
      mediaStreamRef.current = null;
    }
    if (audioCtxRef.current) {
      void audioCtxRef.current.close().catch(() => undefined);
      audioCtxRef.current = null;
    }
    setMicLevel(0);
  }

  function stopPlayback() {
    if (speakCleanupRef.current) {
      speakCleanupRef.current();
      speakCleanupRef.current = null;
    }
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    if (audioElRef.current) {
      audioElRef.current.pause();
      audioElRef.current = null;
    }
    if (audioUrlRef.current) {
      URL.revokeObjectURL(audioUrlRef.current);
      audioUrlRef.current = null;
    }
  }

  function cancelVoiceTurn() {
    turnRunIdRef.current += 1;
    autoSubmitOnStopRef.current = false;
    clearListeningTimers();
    stopPlayback();

    const rec = speechRecRef.current;
    speechRecRef.current = null;
    if (rec) {
      try {
        rec.stop();
      } catch {
        // ignore stop errors when already closed
      }
    }

    const recorder = mediaRecorderRef.current;
    mediaRecorderRef.current = null;
    if (recorder && recorder.state !== "inactive") {
      try {
        recorder.stop();
      } catch {
        // ignore stop errors when already closed
      }
    }
    releaseMediaResources();
    setRecording(false);
    setTranscribing(false);
    setVoicePhase("idle");
  }

  /** Stop active listening cleanly while keeping turnRunId intact so transcription/submit proceeds. */
  function stopListeningNow() {
    clearListeningTimers();
    if (speechRecRef.current) {
      try {
        speechRecRef.current.stop();
      } catch {
        // ignore
      }
      setRecording(false);
      return;
    }
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      try {
        mediaRecorderRef.current.stop();
      } catch {
        // ignore
      }
      setRecording(false);
    }
  }

  useEffect(() => () => {
    void realtimeRoom.current?.disconnect();
    realtimeRoom.current = null;
    setRealtimeState("");
  }, [currentQuestion?.id]);

  useEffect(() => {
    return () => {
      cancelVoiceTurn();
      lastAutoStartedQIdRef.current = null;
    };
  }, []);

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

  useEffect(() => {
    const iv = statusQuery.data;
    if (!iv) return;
    if (iv.status === "scoring" || iv.status === "done" || iv.status === "failed") {
      navigate(`/processing/${iv.interview_id}`, { replace: true });
      return;
    }
    const nextQ = iv.current_question || null;
    setCurrentQuestion(nextQ);
    setAskedCount(iv.progress.asked);
    setTotalCount(iv.progress.total);
    setPreparingNext(iv.status === "active" && !nextQ);
    if (nextQ?.id !== currentQuestion?.id) {
      const limitS = computeQuestionTimeLimitSeconds(nextQ);
      setQuestionElapsedS(0);
      setAllocatedS(limitS);
      setRemainingS(limitS);
      remainingRef.current = limitS;
    }
  }, [statusQuery.data, navigate]);

  useEffect(() => {
    if (!preparingNext) return;
    const timer = window.setInterval(() => void statusQuery.refetch(), 1000);
    return () => window.clearInterval(timer);
  }, [preparingNext, statusQuery.refetch]);

  // Elapsed timer applies in text mode; voice mode uses its per-question countdown during listening.
  useEffect(() => {
    if (isVoiceMode) return;
    const timer = window.setInterval(() => {
      setQuestionElapsedS((prev) => prev + 1);
    }, 1000);
    return () => window.clearInterval(timer);
  }, [currentQuestion?.id, isVoiceMode]);

  useEffect(() => {
    const info = privacyQuery.data;
    if (info && info.tts_engine === "piper" && !info.piper_available) {
      setTtsNotice(info.tts_notice);
    }
  }, [privacyQuery.data]);

  function speakViaBrowserAndAwaitEnd(text: string, runId: number): Promise<SpeakOutcome> {
    return new Promise((resolve) => {
      if (!("speechSynthesis" in window)) {
        resolve("done");
        return;
      }
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      utter.rate = 1.0;

      let settled = false;
      let started = false;
      const wordCount = text.trim() ? text.trim().split(/\s+/).length : 6;
      const maxWaitMs = Math.max(5000, wordCount * 650 + 3500);

      const finish = (outcome: SpeakOutcome) => {
        if (settled) return;
        settled = true;
        window.clearTimeout(startWatchdog);
        window.clearTimeout(maxWatchdog);
        if (speakCleanupRef.current === cancelCleanup) {
          speakCleanupRef.current = null;
        }
        resolve(outcome);
      };

      const cancelCleanup = () => finish("cancelled");
      speakCleanupRef.current = cancelCleanup;

      utter.onstart = () => {
        started = true;
      };
      utter.onend = () => {
        finish(turnRunIdRef.current === runId ? "done" : "cancelled");
      };
      utter.onerror = (evt) => {
        if (turnRunIdRef.current !== runId) {
          finish("cancelled");
          return;
        }
        if (evt.error === "not-allowed") {
          finish("gesture-required");
          return;
        }
        finish("done");
      };

      // Chrome can stall on very long utterances or block speechSynthesis silently before user gesture.
      const startWatchdog = window.setTimeout(() => {
        if (!started && !window.speechSynthesis.speaking) {
          window.speechSynthesis.cancel();
          finish(turnRunIdRef.current === runId ? "gesture-required" : "cancelled");
        }
      }, 2800);
      const maxWatchdog = window.setTimeout(() => {
        window.speechSynthesis.cancel();
        finish(turnRunIdRef.current === runId ? "done" : "cancelled");
      }, maxWaitMs);

      window.speechSynthesis.speak(utter);
    });
  }

  async function speakQuestionAndAwaitEnd(question: QuestionOut, runId: number): Promise<SpeakOutcome> {
    setCaptionsText(question.text);
    stopPlayback();

    const engine = privacyQuery.data?.tts_engine || "";
    if (["piper", "groq", "deepgram"].includes(engine)) {
      try {
        const res = await api.fetchQuestionAudio(interviewId, question.id);
        if (turnRunIdRef.current !== runId) return "cancelled";
        if (res.ok) {
          const url = URL.createObjectURL(res.blob);
          audioUrlRef.current = url;
          const audio = new Audio(url);
          audioElRef.current = audio;
          setTtsNotice("Playing question audio.");

          const outcome = await new Promise<SpeakOutcome>((resolve) => {
            let settled = false;
            const finish = (value: SpeakOutcome) => {
              if (settled) return;
              settled = true;
              window.clearTimeout(maxWait);
              if (audioUrlRef.current === url) {
                URL.revokeObjectURL(url);
                audioUrlRef.current = null;
              }
              if (audioElRef.current === audio) {
                audioElRef.current = null;
              }
              if (speakCleanupRef.current === cancelCleanup) {
                speakCleanupRef.current = null;
              }
              resolve(value);
            };
            const cancelCleanup = () => {
              audio.pause();
              finish("cancelled");
            };
            speakCleanupRef.current = cancelCleanup;

            const maxWait = window.setTimeout(() => {
              audio.pause();
              finish(turnRunIdRef.current === runId ? "done" : "cancelled");
            }, 45_000);

            audio.onended = () => finish(turnRunIdRef.current === runId ? "done" : "cancelled");
            audio.onerror = () => finish(turnRunIdRef.current === runId ? "done" : "cancelled");

            audio.play().catch((playErr: unknown) => {
              const name = playErr instanceof DOMException ? playErr.name : "";
              if (name === "NotAllowedError") {
                finish("gesture-required");
              } else {
                finish("done");
              }
            });
          });

          if (outcome === "gesture-required" || outcome === "cancelled") {
            return outcome;
          }
          return "done";
        }
        setTtsNotice(res.message);
      } catch {
        setTtsNotice("Question TTS unavailable; using browser voice.");
      }
    }

    if (turnRunIdRef.current !== runId) return "cancelled";
    return speakViaBrowserAndAwaitEnd(question.text, runId);
  }

  async function submitConfirmedAnswer(question: QuestionOut, text: string, durationS: number) {
    const clean = text.trim();
    if (!clean || submittingRef.current) return;
    submittingRef.current = true;
    setSubmitting(true);
    setError(null);
    setLiveFeedback(null);
    setVoicePhase("submitting");
    try {
      const res = await api.submitAnswer(interviewId, {
        question_id: question.id,
        text: clean,
        duration_s: Math.min(300, Math.max(1, Math.round(durationS))),
      });
      setAskedCount(res.progress.asked);
      setTotalCount(res.progress.total);
      if (res.feedback) {
        setLiveFeedback(res.feedback);
      }
      if (res.done || !res.next_question) {
        if (res.done) {
          cancelVoiceTurn();
          navigate(`/processing/${interviewId}`);
          return;
        }
        cancelVoiceTurn();
        setCurrentQuestion(null);
        setAnswerText("");
        setVoiceMessage("");
        setCaptionsText("");
        setPreparingNext(true);
        void statusQuery.refetch();
        return;
      }
      cancelVoiceTurn();
      const nextQ = res.next_question;
      const nextLimit = computeQuestionTimeLimitSeconds(nextQ);
      setCurrentQuestion(nextQ);
      setAnswerText("");
      setQuestionElapsedS(0);
      setAllocatedS(nextLimit);
      setRemainingS(nextLimit);
      remainingRef.current = nextLimit;
      setVoiceMessage("");
      setCaptionsText("");
    } catch (err) {
      setError(err);
      setVoicePhase("idle");
    } finally {
      submittingRef.current = false;
      setSubmitting(false);
    }
  }

  async function startListeningForQuestion(
    question: QuestionOut,
    runId: number,
    options: { autoSubmit: boolean; appendBaseText?: string }
  ) {
    if (turnRunIdRef.current !== runId) return;

    const limitS = computeQuestionTimeLimitSeconds(question);
    setAllocatedS(limitS);
    setRemainingS(limitS);
    remainingRef.current = limitS;
    setQuestionElapsedS(0);
    autoSubmitOnStopRef.current = options.autoSubmit;
    clearListeningTimers();

    const startCountdown = () => {
      countdownTimerRef.current = window.setInterval(() => {
        if (turnRunIdRef.current !== runId) {
          clearListeningTimers();
          return;
        }
        const nextRemaining = Math.max(0, remainingRef.current - 1);
        remainingRef.current = nextRemaining;
        setRemainingS(nextRemaining);
        setQuestionElapsedS(limitS - nextRemaining);
        if (nextRemaining <= 0) {
          stopListeningNow();
        }
      }, 1000);
    };

    if (isBrowserStt) {
      const win = window as unknown as {
        SpeechRecognition?: new () => BrowserSpeechRecognition;
        webkitSpeechRecognition?: new () => BrowserSpeechRecognition;
      };
      const RecognitionCtor = win.SpeechRecognition || win.webkitSpeechRecognition;
      if (!RecognitionCtor) {
        setVoicePhase("idle");
        setVoiceMessage("Browser speech recognition is unavailable here; type your answer below.");
        return;
      }
      const recognition = new RecognitionCtor();
      recognition.lang = "en-US";
      recognition.interimResults = true;
      recognition.continuous = true;
      const baseText = (options.appendBaseText ?? "").trim();
      browserTranscriptRef.current = baseText;
      let hasSpoken = false;
      let lastSpeechMs = Date.now();

      recognition.onresult = (evt) => {
        const spoken = Array.from({ length: evt.results.length }, (_, idx) => evt.results[idx][0].transcript)
          .join(" ")
          .trim();
        const combined = baseText && spoken ? `${baseText} ${spoken}` : spoken || baseText;
        browserTranscriptRef.current = combined;
        setAnswerText(combined);
        if (spoken) {
          hasSpoken = true;
          lastSpeechMs = Date.now();
        }
      };
      recognition.onerror = (evt) => {
        clearListeningTimers();
        speechRecRef.current = null;
        setRecording(false);
        setVoicePhase("idle");
        const errCode = evt?.error || "";
        if (errCode === "not-allowed" || errCode === "service-not-allowed") {
          setVoiceMessage("Microphone permission unavailable; type your answer directly below.");
        } else {
          setVoiceMessage("Browser dictation paused; tap Start Voice Turn or type your answer below.");
        }
      };
      recognition.onend = () => {
        clearListeningTimers();
        speechRecRef.current = null;
        setRecording(false);
        if (turnRunIdRef.current !== runId) return;

        const transcript = browserTranscriptRef.current.trim();
        const elapsed = Math.max(1, limitS - remainingRef.current);
        if (!transcript) {
          setVoicePhase("idle");
          setVoiceMessage("No speech detected. Tap Start Voice Turn or type your answer below.");
          return;
        }
        if (autoSubmitOnStopRef.current && autoVoiceEnabledRef.current) {
          setVoiceMessage("Answer received — submitting automatically...");
          void submitConfirmedAnswer(question, transcript, elapsed);
        } else {
          setVoicePhase("idle");
          setVoiceMessage("Transcript ready. Review or edit below, then submit.");
        }
      };

      speechRecRef.current = recognition;
      try {
        recognition.start();
      } catch {
        speechRecRef.current = null;
        setVoicePhase("idle");
        setVoiceMessage("Could not start browser dictation; type your answer below.");
        return;
      }
      setRecording(true);
      setVoicePhase("listening");
      setVoiceMessage(
        options.autoSubmit
          ? `Listening (${formatTimerClock(limitS)} limit). Pause when done to submit automatically.`
          : "Listening in browser... Click Stop Recording when finished."
      );
      startCountdown();
      if (options.autoSubmit) {
        vadTimerRef.current = window.setInterval(() => {
          if (turnRunIdRef.current !== runId) return;
          if (hasSpoken && Date.now() - lastSpeechMs >= BROWSER_STT_SILENCE_MS) {
            stopListeningNow();
          }
        }, 300);
      }
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 },
      });
      if (turnRunIdRef.current !== runId) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      mediaStreamRef.current = stream;
      const recorder = new MediaRecorder(stream);
      chunksRef.current = [];
      recorder.ondataavailable = (evt) => {
        if (evt.data.size > 0) chunksRef.current.push(evt.data);
      };

      // Monitor microphone RMS for a live level meter and optional end-of-answer silence stop.
      try {
        const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
        if (AudioCtx) {
          const ctx = new AudioCtx();
          audioCtxRef.current = ctx;
          if (ctx.state === "suspended") {
            void ctx.resume().catch(() => undefined);
          }
          const source = ctx.createMediaStreamSource(stream);
          const analyser = ctx.createAnalyser();
          analyser.fftSize = 1024;
          source.connect(analyser);
          const samples = new Float32Array(analyser.fftSize);
          let hasSpoken = false;
          let speechFrames = 0;
          let lastSpeechMs = Date.now();

          vadTimerRef.current = window.setInterval(() => {
            if (turnRunIdRef.current !== runId) return;
            analyser.getFloatTimeDomainData(samples);
            let sumSquares = 0;
            for (let i = 0; i < samples.length; i++) {
              sumSquares += samples[i] * samples[i];
            }
            const rms = Math.sqrt(sumSquares / samples.length);
            setMicLevel(Math.min(1, rms * 8));

            if (rms > VAD_RMS_THRESHOLD) {
              speechFrames += 1;
              lastSpeechMs = Date.now();
              if (speechFrames >= 2) hasSpoken = true;
            } else {
              speechFrames = 0;
            }

            if (options.autoSubmit && autoVoiceEnabledRef.current && hasSpoken && Date.now() - lastSpeechMs >= VAD_SILENCE_STOP_MS) {
              stopListeningNow();
            }
          }, 120);
        }
      } catch {
        // Fallback smoothly to timer + manual Finish button if AudioContext is restricted.
      }

      recorder.onstop = async () => {
        clearListeningTimers();
        releaseMediaResources();
        mediaRecorderRef.current = null;
        setRecording(false);
        if (turnRunIdRef.current !== runId) return;

        const mimeType = recorder.mimeType || "audio/webm";
        const blob = new Blob(chunksRef.current, { type: mimeType });
        if (blob.size === 0) {
          setVoicePhase("idle");
          setVoiceMessage("No audio recorded. Tap Start Voice Turn or type your answer below.");
          return;
        }

        setVoicePhase("transcribing");
        setTranscribing(true);
        setVoiceMessage("Transcribing your answer...");
        try {
          const tx = await api.uploadAudio(interviewId, question.id, blob, keepAudio);
          if (turnRunIdRef.current !== runId) return;
          if (tx.fallback_to_text) {
            setVoicePhase("idle");
            setVoiceMessage(tx.message || "Speech-to-text unavailable; please type your answer instead.");
            return;
          }
          const transcript = (tx.transcript || "").trim();
          if (!transcript) {
            setVoicePhase("idle");
            setVoiceMessage("No speech detected in the recording. Tap Start Voice Turn or type your answer below.");
            return;
          }
          setAnswerText(transcript);
          if (autoSubmitOnStopRef.current && autoVoiceEnabledRef.current) {
            setVoiceMessage("Answer received — submitting automatically...");
            const elapsed = Math.max(1, limitS - remainingRef.current);
            await submitConfirmedAnswer(question, transcript, elapsed);
            return;
          }
          const wpm = tx.delivery_metrics ? Math.round(tx.delivery_metrics.words_per_minute) : 0;
          setVoicePhase("idle");
          setVoiceMessage(
            tx.requires_confirmation
              ? "Speech recognition was uncertain. Please review or correct before submitting."
              : `Transcript ready (${wpm} WPM). Review or edit below before submitting.`
          );
        } catch (err) {
          setError(err);
          setVoicePhase("idle");
        } finally {
          setTranscribing(false);
        }
      };

      mediaRecorderRef.current = recorder;
      recorder.start();
      setRecording(true);
      setVoicePhase("listening");
      setVoiceMessage(
        options.autoSubmit
          ? `Listening (${formatTimerClock(limitS)} limit). Speak now — it submits automatically when you finish.`
          : "Recording... Click Stop Recording when finished."
      );
      startCountdown();
    } catch {
      releaseMediaResources();
      setVoicePhase("idle");
      setVoiceMessage("Microphone permission unavailable; allow mic access or type your answer below.");
    }
  }

  async function runVoiceTurn(question: QuestionOut) {
    cancelVoiceTurn();
    const runId = turnRunIdRef.current;
    setError(null);
    setAutoVoiceNeedsGesture(false);
    setVoicePhase("speaking");
    setVoiceMessage("Speaking question...");

    const speakOutcome = await speakQuestionAndAwaitEnd(question, runId);
    if (turnRunIdRef.current !== runId || speakOutcome === "cancelled") return;
    if (speakOutcome === "gesture-required") {
      setVoicePhase("idle");
      setAutoVoiceNeedsGesture(true);
      setVoiceMessage("Tap 'Start Voice Turn' once so your browser allows question audio and microphone access.");
      return;
    }

    await startListeningForQuestion(question, runId, {
      autoSubmit: autoVoiceEnabledRef.current,
    });
  }

  // Automatically speak -> listen -> auto-submit each new question in Voice mode.
  useEffect(() => {
    if (!isVoiceMode || !autoVoiceEnabled || !currentQuestion || preparingNext || privacyQuery.isLoading) {
      return;
    }
    if (lastAutoStartedQIdRef.current === currentQuestion.id) {
      return;
    }
    lastAutoStartedQIdRef.current = currentQuestion.id;
    void runVoiceTurn(currentQuestion);
  }, [isVoiceMode, autoVoiceEnabled, currentQuestion?.id, preparingNext, privacyQuery.isLoading]);

  async function handleSpeakQuestion() {
    if (!currentQuestion) return;
    setError(null);
    setAutoVoiceNeedsGesture(false);
    const runId = ++turnRunIdRef.current;
    setVoicePhase("speaking");
    const outcome = await speakQuestionAndAwaitEnd(currentQuestion, runId);
    if (turnRunIdRef.current === runId && outcome !== "cancelled") {
      setVoicePhase("idle");
    }
  }

  async function handleStartRecordingManual() {
    if (!currentQuestion) return;
    setError(null);
    setVoiceMessage("");
    setAutoVoiceNeedsGesture(false);
    cancelVoiceTurn();
    const runId = turnRunIdRef.current;
    await startListeningForQuestion(currentQuestion, runId, {
      autoSubmit: isVoiceMode && autoVoiceEnabledRef.current,
      appendBaseText: isBrowserStt ? answerText : undefined,
    });
  }

  function handleSkipSpeechAndListen() {
    if (!currentQuestion) return;
    cancelVoiceTurn();
    const runId = turnRunIdRef.current;
    void startListeningForQuestion(currentQuestion, runId, {
      autoSubmit: isVoiceMode && autoVoiceEnabledRef.current,
    });
  }

  function handleStopRecording() {
    stopListeningNow();
  }

  async function handleSubmitAnswer(evt: FormEvent) {
    evt.preventDefault();
    if (!currentQuestion || !answerText.trim()) return;
    const duration = isVoiceMode ? Math.max(1, allocatedS - remainingS) : questionElapsedS;
    await submitConfirmedAnswer(currentQuestion, answerText.trim(), duration);
  }

  async function handleFinishEarly() {
    cancelVoiceTurn();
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
  const wordCount = answerText.trim() ? answerText.trim().split(/\s+/).length : 0;
  const countdownPct = allocatedS > 0 ? Math.max(0, Math.min(100, Math.round((remainingS / allocatedS) * 100))) : 0;
  const lowTimeWarning = isVoiceMode && recording && remainingS <= 15;

  const phaseLabelMap: Record<VoicePhase, string> = {
    idle: autoVoiceNeedsGesture ? "Waiting for click to start audio" : "Ready",
    speaking: "Speaking question...",
    listening: `Listening — ${formatTimerClock(remainingS)} left`,
    transcribing: "Transcribing answer...",
    submitting: "Submitting answer...",
  };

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
          {isVoiceMode ? (
            <span className={`badge ${lowTimeWarning ? "badge-warning" : "badge-info"}`} aria-live="off">
              Time Left: {formatTimerClock(remainingS)} / {formatTimerClock(allocatedS)}
            </span>
          ) : (
            <span className="badge badge-info" aria-live="off">
              Timer: {formatTimerClock(questionElapsedS)}
            </span>
          )}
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
            {isVoiceMode ? (
              <span className="badge badge-info">Allocated: {formatTimerClock(allocatedS)}</span>
            ) : null}
            {currentQuestion.resume_ref ? (
              <span className="badge badge-info">Ref: {currentQuestion.resume_ref}</span>
            ) : null}
          </div>

          <h2 id="active-question-title" style={{ marginTop: 0, fontSize: "1.25rem" }}>
            {currentQuestion.text}
          </h2>

          {isVoiceMode ? (
            <div className="voice-status-card" role="status" aria-live="polite">
              <div className="row-between" style={{ marginBottom: "0.45rem" }}>
                <strong>Voice Flow: {phaseLabelMap[voicePhase]}</strong>
                <label style={{ display: "inline-flex", alignItems: "center", gap: "0.4rem", fontSize: "0.86rem" }}>
                  <input
                    type="checkbox"
                    checked={autoVoiceEnabled}
                    onChange={(e) => {
                      const next = e.target.checked;
                      setAutoVoiceEnabled(next);
                      if (!next) {
                        cancelVoiceTurn();
                        setVoiceMessage("Auto-voice paused. Record manually or type and submit below.");
                      } else if (currentQuestion) {
                        lastAutoStartedQIdRef.current = currentQuestion.id;
                        void runVoiceTurn(currentQuestion);
                      }
                    }}
                  />
                  <span>Hands-free (auto-speak, timed listen &amp; submit)</span>
                </label>
              </div>

              <div className="progress-track" aria-label="Question answer time remaining">
                <div
                  className="progress-fill"
                  style={{
                    width: `${countdownPct}%`,
                    background: lowTimeWarning ? "var(--warning)" : "var(--primary)",
                  }}
                />
              </div>

              {recording && !isBrowserStt ? (
                <div style={{ marginTop: "0.5rem" }}>
                  <div className="muted" style={{ fontSize: "0.8rem", marginBottom: "0.2rem" }}>
                    Microphone level
                  </div>
                  <div className="mic-meter-track">
                    <div className="mic-meter-fill" style={{ width: `${Math.round(micLevel * 100)}%` }} />
                  </div>
                </div>
              ) : null}
            </div>
          ) : null}

          <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", marginBottom: "0.75rem" }}>
            {privacyQuery.data?.livekit_enabled ? (
              <button type="button" className="btn btn-secondary btn-sm" disabled={recording || transcribing || submitting}
                onClick={() => { if (realtimeRoom.current) { void realtimeRoom.current.disconnect(); realtimeRoom.current = null; setRealtimeState(""); } else void connectRealtime(); }}>
                {realtimeState ? "Disconnect Live Voice" : "Connect Live Voice"}
              </button>
            ) : null}

            {isVoiceMode ? (
              <>
                {voicePhase === "speaking" ? (
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    onClick={handleSkipSpeechAndListen}
                  >
                    Skip Audio &amp; Answer Now
                  </button>
                ) : null}
                {recording ? (
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    onClick={handleStopRecording}
                  >
                    {autoVoiceEnabled ? "Finish & Submit Now" : "Stop Recording"}
                  </button>
                ) : null}
                {voicePhase === "idle" ? (
                  <button
                    type="button"
                    className={`btn btn-sm ${autoVoiceNeedsGesture ? "btn-primary" : "btn-secondary"}`}
                    onClick={() => void runVoiceTurn(currentQuestion)}
                    disabled={transcribing || submitting || Boolean(realtimeState)}
                  >
                    {autoVoiceNeedsGesture ? "Start Voice Turn" : "Replay & Answer Question"}
                  </button>
                ) : null}
                {!recording && voicePhase !== "speaking" ? (
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={handleStartRecordingManual}
                    disabled={transcribing || submitting || Boolean(realtimeState)}
                  >
                    {transcribing ? "Transcribing..." : isBrowserStt ? "Dictate Answer" : "Record Answer Only"}
                  </button>
                ) : null}
              </>
            ) : (
              <>
                <button type="button" className="btn btn-secondary btn-sm" onClick={handleSpeakQuestion}>
                  Read Question Aloud
                </button>
                {!recording ? (
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={handleStartRecordingManual}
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
              </>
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

          {isVoiceMode || recording || voiceMessage ? (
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
