import type { QuestionOut } from "../api/client";

const DIFFICULTY_BASE_SECONDS: Record<string, number> = {
  easy: 60,
  medium: 90,
  hard: 120,
};

/**
 * Compute an adaptive answer time budget (in seconds) from question difficulty,
 * question type, and prompt complexity, bounded safely below the 180s STT cap.
 */
export function computeQuestionTimeLimitSeconds(question: Pick<QuestionOut, "difficulty" | "type" | "text"> | null): number {
  if (!question) return 90;

  const difficultyKey = (question.difficulty || "").trim().toLowerCase();
  const typeKey = (question.type || "").trim().toLowerCase();
  const text = (question.text || "").trim();

  let seconds = DIFFICULTY_BASE_SECONDS[difficultyKey] ?? 90;

  if (typeKey === "followup") {
    seconds -= 15;
  } else if (typeKey === "behavioral" || typeKey === "situational") {
    seconds += 15;
  }

  const wordCount = text ? text.split(/\s+/).length : 0;
  const questionMarkCount = (text.match(/\?/g) || []).length;
  const isMultiPart =
    wordCount > 22 ||
    questionMarkCount > 1 ||
    /\b(?:and\s+(?:how|why|what|which)|compare|trade-offs?)\b/i.test(text);
  if (isMultiPart) {
    seconds += 15;
  }

  return Math.min(165, Math.max(45, seconds));
}

/** Format non-negative seconds as MM:SS for interview countdown and elapsed timers. */
export function formatTimerClock(totalSeconds: number): string {
  const safe = Math.max(0, Math.floor(totalSeconds));
  const mins = String(Math.floor(safe / 60)).padStart(2, "0");
  const secs = String(safe % 60).padStart(2, "0");
  return `${mins}:${secs}`;
}
