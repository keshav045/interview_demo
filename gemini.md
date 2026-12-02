# InterviewX implementation and change-impact guide

Updated: 2 December 2026 (Asia/Calcutta).

This document describes the current source tree and the consequences of changing its modules. Symbol names replace the old line-number references, which became inaccurate as the implementation grew. Chronological development records remain in [history.txt](history.txt).

## 1. Current implementation status

The local application supports resume upload and correction, role-based question planning, text answers, recorded voice, LiveKit microphone transport, transcript review, adaptive online follow-ups, six-dimension cloud evaluation, persistent scoring jobs, quota accounting, web/PDF reports, interview history, and deletion.

Online generative inference uses Groq. Neural embeddings and reranking run locally on CPU and do not generate language. Mock and Ollama support remain available in legacy mode for compatibility and offline tests; online mode does not route to them.

The implementation is a working local demo, not a declaration that every acceptance target in the PDF has been achieved. Human-reviewed scoring quality, real-microphone WER/CER, multilingual interruption tests, naturalness ratings, full held-out evaluation, and hosted deployment verification remain pending. Current LiveKit capture processes one utterance per connection and requires transcript confirmation; continuous conversational TTS and neural VAD are not implemented.

## 2. Source tree and ownership of responsibilities

| Location | Responsibility |
| --- | --- |
| `apps/api/app/main.py` | FastAPI factory, middleware, startup checks, evaluation-worker lifecycle, voice-task shutdown |
| `apps/api/app/config.py` | Environment settings, pinned online models, provider/privacy guards, runtime configuration |
| `apps/api/app/deps.py`, `security.py` | Request-scoped settings/database access, authenticated users, Argon2 passwords and JWTs |
| `apps/api/app/api/v1/` | Authentication, resumes, interviews, audio, voice connections, reports, metadata and health routes |
| `apps/api/app/db/` | SQLAlchemy models, engines, sessions, compatibility additions |
| `apps/api/migrations/` | Versioned Alembic schema changes |
| `apps/api/app/llm/` | Structured generation, provider adapters, retries, circuit breakers and routing |
| `apps/api/app/services/` | Parsing, orchestration, evaluation, quota/jobs, speech, retrieval, reports and retention |
| `apps/api/app/data/` | Role profiles, question bank, legacy scoring settings and trusted-reference corpus |
| `apps/api/app/schemas/` | Public API and internal validation contracts |
| `apps/api/app/prompts/` | Versioned extraction, planning, follow-up, legacy judging and coaching templates |
| `apps/web/` | React/TypeScript UI, generated API types and browser-test configuration |
| `docker/`, `docker-compose.yml` | Active application images, proxy settings and local LiveKit container |
| `scripts/` | Launchers, migrations, model preparation and explicit live smoke checks |
| `tests/`, `evals/`, `groundtruth/` | Regression tests, benchmark tooling and retained evaluation datasets |

The obsolete root Dockerfile, `research/`, `apps/demo/`, `docs/LEGACY_CODEMENTOR.md`, and `requirements/research.txt` were removed after backup. They are not runtime dependencies. Root `requirements.txt` now includes only `requirements/base.txt`; development tooling is in `requirements/dev.txt`.

## 3. Configuration: defaults versus the local demo

`Settings` reads the ignored `.env`; `.env.example` documents conservative defaults and contains no API key. `get_settings()` caches settings. Routes use `request.app.state.settings` so test applications can supply isolated configurations. Restart the API after changing environment settings.

| Setting | Default/template | Current demo configuration |
| --- | --- | --- |
| `LLM_MODE` | `legacy` | `online` |
| `PRIVACY_MODE` | `local` | `cloud`, with upload consent |
| `ALLOW_PAID_MODELS` | `false` | `false` |
| `GROQ_FREE_TIER_CONFIRMED` | `false` | Operator confirmed |
| `STT_PROVIDER` | `auto` | Resolves to Groq in online mode |
| `TTS_ENGINE` | `browser` | `groq`, with browser fallback |
| `RAG_BACKEND` | `lightweight` | `neural` when launched with `-NeuralRetrieval` |
| `LIVEKIT_ENABLED` | `false` | Enabled by the realtime launcher |

`validate_online_llm()` requires a key, cloud privacy, and Free-tier confirmation. It rejects paid-model configuration, legacy/mock fallback configuration, non-`:free` OpenRouter backup IDs, and the older Ollama topic-coverage option in online mode. Account billing status is operator-confirmed; model catalog discovery does not independently prove it.

`validate_runtime()` also checks production JWT/CORS settings and Docker availability when code execution is enabled. `validate_llm_privacy()` prevents public LLM endpoints and cloud speech engines in local privacy mode.

## 4. Provider routing and quota accounting

| Task | Online model | Callers |
| --- | --- | --- |
| Resume extraction / fast tasks | `openai/gpt-oss-20b` | Resume extraction pipeline |
| Question planning and follow-ups | `qwen/qwen3.8-27b` | Planner and interview engine |
| Evaluation and coaching | `openai/gpt-oss-120b` | Online evaluator and report builder |
| Fast transcription | `whisper-large-v3-turbo` | Cloud STT |
| Selective transcription verification | `whisper-large-v3` | Cloud STT uncertainty checks |
| English question speech | `canopylabs/orpheus-v1-english` | Optional Groq TTS |

`llm/base.py` defines provider/result contracts, typed errors, JSON parsing and one schema-repair attempt. `llm/openai_compat.py` implements the HTTP chat protocol. `llm/online.py` pins cloud endpoints and request parameters, checks model catalogs, shares provider cooldowns and respects `Retry-After`. `llm/router.py` adds privacy checks, bounded transient retries, circuit breakers and metadata-only telemetry.

Only the interviewer can use an explicitly configured OpenRouter `:free` backup, with zero-price provider filters. Evaluation and extraction remain on the pinned Groq routes. No silent online mock or evaluator substitution is configured.

`services/provider_meter.py` wraps dispatch with durable reservations in `STORAGE_DIR/provider-quota.db`. This separate SQLite ledger avoids writes contending with an open answer transaction. It records reservations and usage using `ProviderQuotaBucket` and `ProviderUsage` models. All instances sharing an account need a shared ledger for these local counters to be effective together.

Chat ceilings come from `QUOTA_*` settings. Whisper reserves request counts and audio seconds, including each verification pass, with a minimum 10-second reservation. Orpheus has a separate conservative request/token budget. Audio seconds are represented using the generic ledger's token-count fields and distinguished by provider/task labels. Provider limits remain authoritative; these counters are local safeguards. Unknown dispatched failures are conservatively charged, while chat quota errors release unused reserved tokens.

Change impact: routing or quota changes affect every extraction, planning, scoring, coaching and speech call. Preserve typed quota exceptions so jobs pause rather than exhaust their normal retry budget.

## 5. Persistence and migration

`db/models.py` defines eleven tables:

| Table | Purpose |
| --- | --- |
| `users` | Registered/guest identity and password hashes |
| `resumes` | File/profile metadata, retention and cloud consent timestamp/provider |
| `interviews` | Role, level, mode, status and persisted state/settings |
| `questions` | Ordered core/follow-up questions and parent links |
| `answers` | Confirmed answer, raw/confirmed transcript fields, delivery metrics and optional audio path |
| `scores` | Rubric dimensions, evidence, flags and evaluator provenance |
| `reports` | Report JSON, PDF location and overall score |
| `audit_events` | Metadata-only audit events |
| `provider_quota_buckets` | Quota windows and reserved/consumed counters |
| `provider_usage` | Request reservation and usage lifecycle |
| `evaluation_jobs` | Idempotency keys, payloads, retries, leases and results |

The main application database and quota ledger use the same relevant ORM definitions but separate storage connections. Do not delete either database during routine cleanup.

Migrations are `0001_initial_schema`, `0002_add_score_judge_provider`, and `0003_online_quota_jobs_consent`. The third migration adds consent, transcript and extra scoring columns plus quota/job tables. `scripts/migrate.py` handles fresh/migrated databases and older development databases created through `create_all`. `db/session.py` enables SQLite foreign keys and supports additive compatibility columns without wiping data.

Change impact: update models and migrations together. Keep answer/job commits atomic and preserve owner checks and delete cascades.

## 6. Resume processing and consent

`api/v1/resumes.py` requires `cloud_consent=true` before reading a cloud-mode upload. It persists the consent timestamp/provider and an audit event. `services/resume_parser.py` validates signatures, file size/page limits and DOCX safety, then extracts text through a bounded subprocess. `_resume_extract_worker.py` contains PDF/DOCX extraction helpers.

`services/resume_extractor.py` redacts direct contact details from outbound resume text, validates structured profiles, normalizes skill aliases and computes parse confidence. The UI supports correcting the profile before planning. Interview creation refuses a cloud-mode resume without saved consent. Redaction minimizes exposure; it is not a guarantee that every identifier in arbitrary content is removed.

Change impact: edits to profile fields affect extraction prompts, schemas, question planning, skill coverage, reports, and generated frontend types.

## 7. Online interview state and durable evaluation

`question_planner.py` uses role YAML profiles and the question bank to create a validated plan. `interview_engine.py` owns creation, answer persistence, question order, follow-up limits, progress and finishing.

The online answer path is:

1. Validate ownership/current question and save the confirmed answer plus pending audio metadata.
2. Enqueue an `evaluate` job in the same database transaction.
3. Acknowledge the saved answer immediately; the UI polls interview status while the next question is prepared.
4. The worker evaluates the answer and persists the score before attempting further provider calls.
5. For eligible nonfinal core questions, choose a follow-up or advance to the next core question.
6. Finishing enqueues report work; reports return HTTP 202 while pending and HTTP 200 when available.

`advance_online_interview_after_scoring()` considers correctness, depth and concept coverage. A mean at or below 3 can trigger one follow-up per core question, with at most three per interview, provided the score is not flagged for review. Existing follow-ups and current-index/status guards prevent duplicate insertion and backward transitions on retry. Legacy difficulty adaptation exists separately; the online path does not implement the complete strong-answer difficulty policy from the PDF.

`quota_jobs.py` contains atomic reservation, enqueue, claim, completion and failure helpers. `job_worker.py` runs one polling consumer per API process, with a 1,800-second lease for evaluation work. Ordinary failures have bounded retries; quota pauses retain the job and do not consume that retry budget. Terminal failure marks the interview failed, and the owner can retry saved evaluation.

The UI resumes polling after reload, shows a saved-answer message while processing is paused, and provides retry controls. Voice connections themselves are in-memory tasks and must reconnect after API restart; they are not durable scoring jobs.

## 8. Scoring and trusted references

`services/online_judge.py` defines `OnlineDimension`, `OnlineJudgment`, and `evaluate_online()`. The current prompt version is `judge-v4.1`. Online scoring accepts concise answers instead of applying the legacy minimum-word gate.

| Dimension | Weight |
| --- | --- |
| Correctness | 30% |
| Depth | 20% |
| Relevance | 15% |
| Concept coverage | 15% |
| Practical understanding | 10% |
| Clarity | 10% |

Online dimension scores range from 0 to 5. Practical understanding can be null when inapplicable; `compute_online_score()` renormalizes applicable weights. The online answer percentage is `20 * weighted_mean(score)`. Delivery confidence does not affect it. Competency-weighted aggregation and the separate role-fit summary are in `aggregator.py`; role fit also includes resume skill coverage.

Nonzero dimension scores require an exact, case-sensitive answer substring. Unknown retrieved source IDs or invalid evidence trigger one bounded semantic-repair attempt, then a typed output failure. Missing/uncertain references produce `requires_review`. Factual errors and source IDs appear separately from verbatim answer quotes in reports. A review flag currently labels the result; a human adjudication workflow is not implemented.

`judge.py` routes full online evaluation to this implementation. Legacy single/multi-run judging, 1-to-5 schemas, word/gibberish gates and median aggregation remain for compatibility. Do not apply legacy scoring assumptions to V4 reports.

### Retrieval implementation

`data/knowledge_base/v1.yaml` contains independently authored technical references, not candidate answers or held-out expected scores. `trusted_retrieval.py` loads versioned chunks with stable source/chunk IDs, filters eligible chunks, performs BM25 retrieval, reciprocal rank fusion, optional reranking and bounded prompt serialization. It also defines Precision@K, Recall@K, reciprocal-rank and nDCG metrics.

`RAG_BACKEND=lightweight` uses signed subword hashing and a deterministic overlap reranker. `RAG_BACKEND=neural` uses `neural_retrieval.py`: BGE-small-en-v1.5 cosine retrieval and an ONNX MiniLM-L6 cross-encoder through FastEmbed. Models use CPU, two threads, bounded batches and serialized inference. Reference vectors are cached in memory; model files are cached under `storage/retrieval_models`.

Run `scripts/prepare_retrieval.py` to explicitly download/warm models. Runtime neural loading uses local cached files only. Missing model files should be repaired through preparation, not by substituting fabricated scores. The small authored corpus still needs broader role coverage and independently labeled retrieval evaluation.

## 9. Voice capture, transcription and speech output

### Recorded voice and Groq Whisper

`services/stt.py` validates audio, locates ffmpeg, converts to 16kHz mono WAV, supports local faster-whisper in legacy mode, and calculates delivery metrics. `services/cloud_stt.py` calls Groq Whisper Turbo and selectively verifies uncertain speech with Large V3. A bounded sanitized glossary comes from resume skills and role topics.

Uncertainty uses log probability, no-speech, compression and transcript-disagreement signals; these are not calibrated confidence probabilities. `AudioTranscriptResponse` exposes raw transcript, verification/confirmation flags, quality flags, delivery metrics and fallback state. Candidate edits become the confirmed answer while raw recognition text remains separate. Raw audio is deleted by default; retained recordings require opt-in.

### LiveKit

`api/v1/voice.py` issues owner-scoped connection information only for an active interview's current question, checking consent in cloud mode. It starts/cancels an in-process bridge per interview. `realtime_voice.py` creates 15-minute room tokens: candidates can publish microphone audio, while the bridge subscribes and publishes transcript/status data.

`UtteranceBuffer` uses energy-based detection, 200ms pre-roll, approximately 1.2 seconds of silence, a minimum voiced segment, and a 175-second bound. The bridge receives bounded 16kHz mono frames, submits one completed utterance to the authenticated audio endpoint, and returns the transcript over the LiveKit data channel. `VOICE_API_URL` is restricted to a local/private host.

The browser cancels question playback on a listening event. It disconnects after receiving a transcript, and the candidate reviews and submits text before reconnecting for the next question. This is utterance capture with interruption handling, not an uninterrupted streaming assistant. Disconnecting before transcription discards the in-memory utterance.

### TTS

`services/tts.py` supports browser speech, Piper server WAVs, and Groq Orpheus English. The older Edge-TTS hook is unavailable and is not a critical path. WAV cache keys include engine and normalized question text.

Groq TTS requires cloud mode, a configured key, Free-tier confirmation and accepted provider model terms. The current implementation accepts questions up to 200 characters and uses the Hannah voice. Longer questions, exhausted quota or provider failures fall back to browser speech. The provider's initial `model_terms_required` error was resolved by the owner; a live greeting generated a 222,790-byte WAV. `.env` now enables Groq speech; the distributable example retains browser speech as default.

## 10. API and frontend change map

Routes below are under `/api/v1` except root health probes.

| Route family | Responsibility |
| --- | --- |
| `/auth/register`, `/auth/login`, `/auth/guest`, `/auth/account` | Identity/session issuance and account deletion |
| `/resumes`, `/resumes/{resume_id}`, `/resumes/{resume_id}/profile` | Consent, parsing, review and removal |
| `/interviews`, `/interviews/{id}`, `/interviews/{id}/answers`, `/interviews/{id}/finish` | Session planning, state, answers and completion |
| `/interviews/{id}/audio`, `/interviews/{id}/questions/{question_id}/audio` | Answer transcription and question WAV playback |
| `/interviews/{id}/voice` | Authenticated LiveKit connection and bridge startup |
| `/interviews/{id}/retry-evaluation` | Requeue the owner's failed saved jobs |
| `/interviews/{id}/report`, `/interviews/{id}/report.pdf` | Pending/completed JSON and PDF report delivery |
| `/meta/roles`, `/meta/privacy` | Role options and nonsecret runtime disclosures |
| `/healthz`, `/readyz`, `/api/v1/dev/metrics` | Liveness, database/provider readiness and development timings |

`InterviewRoomPage.tsx` handles question/progress display, waiting/recovery, recorded audio, LiveKit, transcript review and question playback. `NewInterviewPage.tsx` handles consent/upload/profile editing. `ProcessingPage.tsx` polls reports and retries saved evaluation. `ReportPage.tsx` shows six-dimension results, sources, factual issues, review notices, coaching and PDF download. History, settings and account deletion remain separate pages.

Change impact: schema/route changes require exporting `app.openapi()` to `docs/openapi.json`, then running `npm run gen:api` in `apps/web`. Keep `src/api/client.ts`, generated `schema.d.ts` and page behavior aligned. Never put provider credentials into frontend variables or bundles.

## 11. Reports, retention and operational controls

`report_builder.py` assembles validated question evidence, source references, factual issues, skill coverage, review flags and coaching. Coaching validation links advice to a question or skill. `pdf_report.py` renders scores, the online six-axis radar, evidence, review notices and action plans. Existing report rows are reused, and missing PDFs can be regenerated.

`retention.py` purges expired files/records through an explicit runner; run/schedule it operationally. Account/interview/resume deletion enforce ownership. `core/` contains stable error envelopes, request IDs, security headers, rate limits, metadata-only logging and timing. Optional Sentry/Langfuse integrations are configured separately. Code execution remains disabled by default and requires Docker in production.

## 12. Running, testing and cleanup

| Command | Purpose |
| --- | --- |
| `./scripts/start_local.ps1` | Default API 8000 and web 5173; migrations first |
| `./scripts/start_realtime.ps1 -NeuralRetrieval` | LiveKit plus API 8001/web 5174, with prepared neural retrieval |
| `python scripts/migrate.py` | Apply/adopt schema migrations from the repository root |
| `python scripts/prepare_retrieval.py` | Prepare and smoke-test BGE/MiniLM model caches |
| `python scripts/smoke_online.py` | Explicit anonymous live text-to-report/PDF check |
| `python scripts/smoke_speech.py <wav>` | Explicit synthetic Groq transcription check |
| `python scripts/smoke_realtime.py <wav>` | Real local WebRTC-to-Groq smoke, followed by test-data deletion |
| `python scripts/smoke_tts.py` | Short anonymous Orpheus availability check |
| `python groundtruth/validate_gt.py` | Structural checks on the retained 500-row synthetic GT V2 dataset |
| `python evals/online_eval/run_gt_v2.py --split dev --limit 10` | Quota-bounded checkpointed development evaluation |

The realtime launcher uses Docker Compose project `interviewx-voice`, `docker/livekit.compose.yml`, and LiveKit server `v1.13.11`. Development ports are bound to loopback; development credentials are unsuitable for a public deployment. API/web production images remain in `docker/api.Dockerfile` and `docker/web.Dockerfile`. The removed root Dockerfile must not be used.

`evals/online_eval/run_gt_v2.py` sends question, answer and rubric topics while keeping labels/reference answers/rationales local. It checkpoints completed rows, pauses cleanly on quota exhaustion and rejects a checkpoint with a different split/prompt version. It currently selects nonempty answers and reports MAE, within-one agreement and score coverage. Freeze retrieval configuration manually as well; the checkpoint guard does not compare all retrieval settings.

Latest recorded verification and limits:

- Fresh post-cleanup full suite: 114 passed in 42.87 seconds. Previously recorded desktop/mobile Playwright flows: 2 passed; frontend production build passed.
- Cleanup exposed one test reading the real `.env` TTS choice. The default-mode test now constructs `Settings(_env_file=None)`; its affected voice suite passed all 9 tests before the successful full rerun.
- Ruff passed for active application/tests/scripts and the online benchmark; mypy passed across 66 application files. `pip check` reported no broken requirements. These do not imply a fresh dependency-vulnerability audit or hosted deployment certification.
- Earlier full coverage run: 104 tests passed with 86.27% coverage; that percentage is a historical measurement, not a new coverage result for the 114-test suite.
- Anonymous live text smoke: 32.89ms answer acknowledgement, 3,300.03ms judging, 4,943.47ms report stage, 81,382-byte PDF and `used_mock=false`.
- Real synthetic WebRTC/Groq transcription succeeded, with raw audio not retained. BGE/MiniLM retrieved the expected reference on a CPU smoke query. Orpheus produced a real 222,790-byte WAV after terms acceptance.
- Three synthetic development cases improved from MAE 0.9375 / within-one 68.75% to MAE 0.50 / within-one 83.33% with 100% score coverage after prompt tuning. These are in-sample calibration results, not held-out or human-validated accuracy.

The cleanup removed 50.7MB of regenerable cache/build/test output and the separately backed-up legacy source. Keep `.env`, application databases, `storage/provider-quota.db`, uploaded user data, retained audio, reports, model caches, current ground truth, tests, prompts and schemas. Do not treat the entire `storage/` directory as disposable. `venv/` and `node_modules/` are required by the current local setup. Cache directories can reappear during normal development and are ignored by Git.

## 13. Remaining PDF acceptance work

Complete independently reviewed scoring/role coverage; run frozen held-out evaluation and concept/classification metrics; collect labeled English/Hindi/Hinglish microphone data and WER/CER/technical-term results; evaluate interruptions and noisy-room behavior; rate TTS naturalness/pronunciation; implement/test continuous streaming speech and neural VAD if required; and verify production hosting, TLS/WebRTC networking, storage and container builds. No completion percentage substitutes for those acceptance checks.

## 14. Hosted Render and multi-provider routing

- `config.py`, `llm/online.py`, `services/cloud_stt.py`, and `services/tts.py` support `ONLINE_PROVIDER=groq|nvidia|gemini|openrouter`, `STT_PROVIDER=auto|local|groq|deepgram|browser` (`DeepgramSTTProvider` with `nova-3`, `smart_format`, `utterances`, and PII-filtered `keyterm` parameters), and `TTS_ENGINE=browser|piper|deepgram|groq|edge-tts` (`_synthesize_deepgram` with `aura-2-thalia-en` WAV synthesis up to 2,000 chars and browser fallback).
- `provider_meter.py` uses Postgres directly when `DATABASE_URL` is non-SQLite (retaining `provider-quota.db` isolation for SQLite). `job_worker.py` (`recover_interrupted_jobs`) reclaims stale running leases on startup and rescues interviews stuck in `scoring`.
- `api/v1/ops.py` adds token-protected `POST /api/v1/ops/retention` triggered daily by `.github/workflows/retention-cron.yml`.
- `render.yaml` defaults to `ONLINE_PROVIDER=nvidia` + `STT_PROVIDER=deepgram` + `TTS_ENGINE=deepgram` on `docker/render.Dockerfile` (`requirements/hosted.txt`), with `VITE_API_BASE_URL` host normalization in `client.ts`, SPA rewrite `/* -> /index.html`, conditional Live Voice visibility, and `SpeechRecognition` fallback in `InterviewRoomPage.tsx`. See [docs/DEPLOY_RENDER.md](docs/DEPLOY_RENDER.md).
