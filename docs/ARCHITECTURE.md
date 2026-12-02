# InterviewX Architecture

**InterviewX** is a resume-based AI technical interview and evaluation platform.

## Repository Layout

```
interview_chatbot/
  docker/                  # Multi-stage non-root api.Dockerfile, web.Dockerfile, nginx.conf (CSP)
  docker-compose.yml       # api + web + optional ollama & postgres profiles
  scripts/                 # One-command start_local.ps1 and start_local.sh launchers
  .github/
    dependabot.yml         # Automated pip, npm, and GitHub Actions updates
    workflows/ci.yml       # ruff, mypy, pytest (>=75% cov), bandit, pip-audit, OpenAPI, E2E, Docker
  apps/api/
    alembic.ini            # Alembic migration config
    migrations/            # SQLAlchemy migrations (0001_initial_schema, 0002_add_score_judge_provider)
    app/
      main.py              # FastAPI app factory, rate-limit middleware & startup checks
      config.py            # pydantic-settings BaseSettings, role-split LLM & prod guardrails
      deps.py              # Settings, DB session, and JWT Bearer dependencies
      security.py          # Argon2 + PyJWT helpers
      api/v1/              # auth, resumes, interviews, reports, meta, health, dev (metrics)
      core/                # structlog JSON logging, error envelope, request_id & security headers,
                           # stage timing metrics, slowapi rate limiting, optional Sentry & Langfuse
      db/                  # SQLAlchemy 2 base, session/engine, additive schema guard, 8 ORM tables
      services/            # code_executor, resume_parser/extractor, role_loader,
                           # question_planner, interview_engine, judge, delivery_metrics,
                           # aggregator, stt, tts, report_builder, pdf_report, retention
      llm/                 # LLMProvider protocol, Mock/Ollama/OpenAICompat, LLMRouter (no silent mock)
      prompts/             # Versioned prompt markdown templates
      data/                # scoring_config.yaml + roles/*.yaml + question_bank.yaml
      schemas/             # common, resume, interview, scoring, audio, report Pydantic contracts
  apps/web/                # React + TypeScript Vite SPA (OpenAPI generated types, Recharts, Playwright config)
    src/api/               # openapi-typescript schema.d.ts + openapi-fetch client
    src/pages/             # Landing, NewInterview, InterviewRoom, Processing, Report, History, Settings
    src/components/        # Layout, ErrorBanner
    src/styles/            # Responsive CSS with accessibility focus & mobile rules
  docs/
    openapi.json           # Exported FastAPI OpenAPI schema driving TS client generation
    SECURITY_CHECKLIST.md  # Section 15 security, privacy, ethics, and audit log
    DEMO_SCRIPT.md         # 5-minute guided live demo script
    screenshots/           # Playwright UI screenshots rendered in README.md
  evals/
    resume_eval/           # 10-resume extraction corpus and recall runner
    judge_eval/            # 45-pair calibration dataset, run_eval.py, report.md
    voice_eval/            # 5-recording speech benchmark measuring CPU RTF
  tests/                   # unit/, integration/, security/, e2e/ (Playwright)
```

## V4 online provider routing

`LLM_MODE=online` runs through the existing `LLMRouter`. Resume extraction uses Groq GPT-OSS 20B, planning and follow-ups use Groq Qwen 3.8 27B, and scoring and coaching use Groq GPT-OSS 120B. An optional OpenRouter `:free` model can handle planning and follow-ups with zero-price routing filters. Groq receives the existing Pydantic JSON schemas, and responses still go through local validation.

Startup and `/readyz` check provider catalogs for the configured models. Provider cooldowns and circuit breakers are shared within each API process. The backend logs model, provider, latency, token usage, and finish reason. Account-tier confirmation is configured by the operator. See [V4 online development](../README.md#v4-online-development) for setup and the remaining release work.

## Hosted Render & Multi-Provider Support

- **Selectable online providers (`config.py`, `llm/online.py`, `llm/router.py`):** `ONLINE_PROVIDER` selects `groq` (default in `.env.example`), `nvidia` (`render.yaml` Blueprint default, sending `json_schema` `response_format`), `gemini`, or `openrouter`, with per-role `ONLINE_MODEL_*` overrides and configurable judge token/RAG budgets (`ONLINE_JUDGE_MAX_TOKENS`, `ONLINE_RAG_MAX_CHARS`).
- **Deepgram STT/TTS & Hosted Controls (`services/cloud_stt.py`, `services/tts.py`, `api/v1/interviews.py`):** `STT_PROVIDER=deepgram` uses Deepgram `Nova-3` (`language=multi`, smart formatting, utterances, PII-filtered `keyterm` hints); `TTS_ENGINE=deepgram` synthesizes WAV audio via Deepgram `Aura-2` (`aura-2-thalia-en`, `<= 2000` chars) with browser fallback.
- **Hosted deployment hardening (`render.yaml`, `docker/render.Dockerfile`, `requirements/hosted.txt`):** Lean Docker image omits local ML/WebRTC wheels (`faster-whisper`, `fastembed`, `pandas`, `livekit`) for 512 MB Render Free Web Services and binds `$PORT`. `normalize_database_url` converts `postgres://` to `postgresql://` with `pool_pre_ping=True`, `provider_meter.py` writes quota buckets to Postgres when non-SQLite, `ephemeral_storage=true` removes raw resume files after parsing, and `POST /api/v1/ops/retention` enables token-protected scheduled cleanup (`.github/workflows/retention-cron.yml`).
- **Crash/sleep job recovery (`services/quota_jobs.py`, `services/job_worker.py`, `main.py`):** Startup calls `recover_interrupted_jobs` to re-queue stale running evaluation jobs and mark exhausted interviews cleanly; `POST /interviews/{id}/retry-evaluation` reclaims stale running locks (>60s) alongside failed jobs.
- **Browser STT & conditional Live Voice (`api/v1/meta.py`, `InterviewRoomPage.tsx`):** `PrivacyInfoResponse` exposes `livekit_enabled` and `stt_provider`; the room hides `"Connect Live Voice"` when `LIVEKIT_ENABLED=false` and supports browser `SpeechRecognition` dictation when `STT_PROVIDER=browser`. See [docs/DEPLOY_RENDER.md](DEPLOY_RENDER.md).

## Phase 11 Local Free Stack & Telemetry Additions (Packages A, B, E)

- **Role-Split Local Ollama Wiring (`config.py`, `llm/ollama.py`, `llm/router.py`, `api/v1/health.py`)**:
  - `OllamaProvider` posts to `/api/chat` with structured `format` JSON schema, `options.num_ctx` (`OLLAMA_NUM_CTX=4096`), `keep_alive` (`OLLAMA_KEEP_ALIVE="30m"`), and role-specific HTTP timeouts (`LLM_TIMEOUT_INTERVIEWER_S=30.0`, `LLM_TIMEOUT_JUDGE_S=90.0`).
  - Supports separate interviewer and judge endpoints/models via `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_MODEL_INTERVIEWER` and `LLM_PROVIDER_JUDGE`, `LLM_BASE_URL_JUDGE`, `LLM_MODEL_JUDGE`.
  - `LOCAL_LLM_HOSTS` (`localhost,127.0.0.1,::1` default) permits explicit loopback, private IP, or single-label Docker service hostnames (e.g., `ollama`, `host.docker.internal`) under `PRIVACY_MODE=local` while rejecting any public FQDN.
  - `GET /readyz` verifies Ollama `/api/tags` reachability (`503 LLM_UNAVAILABLE`) and confirms every configured interviewer/judge/fallback model is pulled (`503 LLM_MODEL_MISSING`).
- **Explicit Mock Provenance & No Silent Fallback (`config.py`, `llm/router.py`, `core/errors.py`, `migrations/0002_...`, `pdf_report.py`, `ReportPage.tsx`)**:
  - `ALLOW_MOCK_FALLBACK=false` by default (prohibited in `ENV=prod`). `MockProvider` executes only when explicitly configured via `LLM_PROVIDER=mock` or in `ENV=dev` with `ALLOW_MOCK_FALLBACK=true`.
  - Failing primary providers retry boundedly or try an optional configured `LLM_FALLBACK_MODEL` on the same real provider; exhausted failures raise `LLMUnavailableError`, mapped by `errors.py` to HTTP `503 LLM_UNAVAILABLE` (`interview.status="failed"` cleanly on background scoring failures).
  - `Score.judge_provider` (migration `0002_add_score_judge_provider`) and `ReportMeta` (`judge_provider`, `judge_model`, `interviewer_provider`, `interviewer_model`, `used_mock`) record exact execution provenance. Whenever any mock output contributed, `ReportPayload.mock_warning`, the PDF header, and `ReportPage.tsx` render `"Generated with the mock provider - not a real evaluation"`.
- **Stage Latency Instrumentation (`core/timing.py`, `api/v1/dev.py`)**:
  - `stage_timer` wraps `upload`, `convert`, `stt`, `judge`, and `report`, emitting metadata-only `stage_timing` logs (never resume/answer text) and accumulating bounded percentile samples.
  - `GET /api/v1/dev/metrics` returns `{stages: {count, p50_ms, p95_ms, max_ms}}` in `ENV=dev` and returns `404` when `ENV=prod`.
- **Evaluation Ground-Truth & Real-Model Benchmarking (`evals/judge_eval/`, `services/topic_coverage.py`)**:
  - Synthetic baseline rows (`dataset.jsonl`) carry `"label_source": "synthetic"` and are excluded from headline quality metrics by default. Blind dual-rater labeling uses `make_label_sheet.py` -> `import_labels.py` -> `agreement.py`.
  - `bench_models.py` runs 3-repeat multi-model benchmarks tracking Spearman (C/D/R), within-1%, MAE, repeat SD, first-try `schema_valid`%, injection failures, P50/P95 latency, peak VRAM, train/test anchor splits, single-dimension scoring, JSON-schema ablations, and optional `topic_coverage.py` (`nomic-embed-text` cosine coverage with `coverage < 0.2 -> depth <= 3` cap, disabled until proven on human ground truth).

## Security & Operations (Phase 9)

- **Rate Limiting (`core/rate_limit.py`)**: Enforced per authenticated `user_id` or fallback client `ip` via `slowapi` (`60/minute` default, `10/minute` uploads, `20/minute` LLM and auth endpoints), returning HTTP `429 RATE_LIMITED`. Guest accounts additionally enforce a `GUEST_DAILY_INTERVIEW_CAP=5` daily ceiling in `services/interview_engine.py`.
- **Security Headers (`core/middleware.py`)**: Stamps `X-Request-ID`, `X-Content-Type-Options: nosniff`, `Referrer-Policy`, `X-Frame-Options: DENY`, `Permissions-Policy`, API `Content-Security-Policy`, and `Strict-Transport-Security` (when `ENV=prod`).
- **Retention & Deletion (`services/retention.py`, `DELETE /api/v1/auth/account`)**: Nightly purge (`python -m app.services.retention`) removes expired resumes (`delete_after <= now`), expired interviews/PDFs/audio artifacts, and expired guest rows. Production Postgres backups use daily `pg_dump` or provider snapshots.
- **Optional Observability (`core/observability.py`)**: Activates Sentry (with PII/header scrubber) when `SENTRY_DSN` is set, and metadata-only Langfuse LLM telemetry when `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are configured.

## Runtime Architecture (Phases 1-7)

1. **Voice Upload & Transcoding (`services/stt.py`, `POST /api/v1/interviews/{id}/audio`)**:
   - Enforces 10 MB size cap, validates audio magic bytes, converts uploads to 16 kHz mono PCM WAV via `ffmpeg` (`imageio-ffmpeg` fallback), and enforces the 3-minute (`180s`) cap.
   - Configured via `STT_MODEL` (`base`, multilingual), `STT_LANGUAGE` (empty auto-detect), `STT_BEAM_SIZE` (`5`), `STT_DEVICE` (`cpu`), `STT_COMPUTE` (`int8`), and `STT_INITIAL_PROMPT`. `build_stt_domain_prompt` injects non-PII `ResumeProfile.skills` + role topics (`<200` tokens) as `initial_prompt`/`hotwords`, and `condition_on_previous_text=False` prevents trailing pause loop hallucinations.
   - Computes WPM (excluding pauses `> 0.7s`), `filler_rate`, `hedge_rate`, `pause_count_long` (`> 2.0s`), `response_latency_s`, and proxy `confidence_score` (`1..5`).
   - Deletes audio immediately by default (`keep_audio=false`), preserves pending delivery metrics across transcript review/edits so the corrected text is scored while metrics stay tied to the original audio, and falls back gracefully (`fallback_to_text=true`) when STT is unavailable.
2. **Question Audio & Privacy Guard (`services/tts.py`, `GET /api/v1/interviews/{id}/questions/{question_id}/audio`, `InterviewRoomPage.tsx`)**:
   - Supports `TTS_ENGINE=browser|piper|edge-tts` with `PIPER_BIN` and `PIPER_MODEL` (`.onnx`). Local privacy mode (`PRIVACY_MODE=local`) enforces the `Piper -> browser SpeechSynthesis` chain and blocks `edge-tts` at startup/runtime.
   - Question WAV files are synthesized atomically and disk-cached under `STORAGE_DIR/tts_cache/{sha256(question_text)}.wav`. When Piper is not installed or unavailable (`503 TTS_UNAVAILABLE`), the web UI displays a non-blocking notice and falls back cleanly to browser `SpeechSynthesis`.
3. **Evaluation Report Builder & PDF Export (`services/report_builder.py`, `services/pdf_report.py`, `api/v1/reports.py`)**:
   - Completion (`done=true` or `POST /finish`) transitions interview status to `"scoring"` and triggers idempotent background scoring refinement + report persistence into the `reports` table before flipping status to `"done"`.
   - Generates structured `CoachOutput` from scores, verbatim evidence, delivery metrics, and matched/missing skills; enforces strict link validation requiring every strength, gap, and action item to reference a question index or skill while rejecting generic advice (`"practice more"`).
   - Renders multi-page ReportLab PDF reports with an embedded Matplotlib `Agg` 4-dimension radar chart, skill coverage table, voice delivery metrics (voice mode), per-question evidence blocks, 7-day measurable action plan, disclaimer (`"Practice feedback only. Not a hiring decision."`), and model/prompt provenance.
   - `GET /api/v1/interviews/{id}/report` and `GET /api/v1/interviews/{id}/report.pdf` enforce owner checks, return HTTP `202` while `status == "scoring"`, and return `200` idempotently once built.
