# InterviewX

**A Free-Stack, Resume-Grounded AI Mock Interview & Evaluation Platform**

InterviewX conducts structured text and voice mock interviews grounded in a candidate's uploaded resume, scores answers against transparent competency rubrics with verbatim quote evidence verification, and delivers an interactive web report plus a multi-page PDF coaching plan.

---

## Architecture Overview

```
+-------------------------------------------------------------------+
| React + TypeScript Frontend (apps/web, port 5173)                 |
| - OpenAPI-generated types (openapi-typescript + openapi-fetch)    |
| - Recharts Radar & Trend charts, MediaRecorder, SpeechSynthesis   |
| - Nginx reverse proxy + strict web CSP (docker/nginx.conf)        |
+--------------------------------+----------------------------------+
                                 | HTTPS / REST JSON + FormData
                                 v
+-------------------------------------------------------------------+
| FastAPI Backend (apps/api, port 8000)                             |
| - Security: Argon2 + PyJWT, IDOR ownership, slowapi rate limits   |
| - Resume Pipeline: magic-byte/page validation, 10s subprocess     |
|   PyMuPDF/pdfplumber/DOCX extraction, PII redaction, normalization|
| - Engine: YAML role profiles, Jaccard anti-repeat planner, depth  |
|   follow-up cap, difficulty adaptation, 45-min cap                |
| - Voice Pipeline: ffmpeg 16kHz mono WAV, Silero VAD +             |
|   faster-whisper timestamps, deterministic delivery confidence     |
| - Evaluator: Gate checks, verbatim quote check, multi-run median  |
| - Reports: Linked coach-v1 plan, Matplotlib radar + ReportLab PDF |
+----------------+-------------------------------+------------------+
                 |                               |
                 v                               v
+--------------------------------+  +-------------------------------+
| SQLite / Postgres + Alembic    |  | LLMRouter (privacy_mode guard)|
| - 8 normalized tables          |  | - MockProvider (offline demo) |
| - Storage volume + 30d purge   |  | - Ollama (localhost)          |
+--------------------------------+  | - OpenAI-compatible free tier |
                                    +-------------------------------+
```

---

## Quickstart (Fresh Clone to Running Demo in < 10 Minutes)

### Option A: One-Command Local Start (Recommended on Windows / Dev Hosts)

Requires Python 3.11+ and Node.js 20+.

1. **Create virtual environment & install API dependencies:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\pip.exe install -r requirements/base.txt -r requirements/dev.txt
   ```
2. **Install frontend packages:**
   ```powershell
   cd apps/web
   npm install
   cd ..\..
   ```
3. **Run API migrations + backend + web UI in one command:**
   - Windows PowerShell:
     ```powershell
     ./scripts/start_local.ps1
     ```
   - macOS / Linux Bash:
     ```bash
     ./scripts/start_local.sh
     ```
4. Open `http://127.0.0.1:5173`, click **Continue as Guest**, and upload a sample resume from `evals/resume_eval/samples/01_genai_standard.pdf`.

### Option B: Docker Compose (Multi-Stage Containers)

Starts the non-root FastAPI (`8000`) and Nginx+React (`5173`) services using `MockProvider` by default:

```bash
cp .env.example .env
docker compose up --build
```

Optional profiles:
- **Local Ollama LLM container:** `docker compose --profile ollama up`
- **Postgres 16 database container:** `DATABASE_URL=postgresql://interviewx:interviewx@postgres:5432/interviewx docker compose --profile postgres up`

---

## V4 online development

For development with the synthetic sample resumes and answers, copy `.env.example` to `.env` in the repository root and set:

```env
LLM_MODE=online
PRIVACY_MODE=cloud
GROQ_API_KEY=
GROQ_FREE_TIER_CONFIRMED=true
ALLOW_PAID_MODELS=false
```

Set `GROQ_API_KEY` to a key from a Groq organization on the Free tier, and confirm the tier in the Groq Console before setting `GROQ_FREE_TIER_CONFIRMED=true`. The model catalog API reports availability. The billing confirmation comes from the operator. [Groq billing](https://console.groq.com/docs/billing-faqs) · [Groq account limits](https://console.groq.com/docs/rate-limits)

Start the app with the local launcher. Check `http://127.0.0.1:8000/readyz` for provider reachability and model availability. Online mode pins Qwen 3.8 27B for question planning and follow-ups, GPT-OSS 20B for resume extraction, and GPT-OSS 120B for scoring and coaching. An optional `BACKUP_MODEL` and `OPENROUTER_API_KEY` enable a concrete OpenRouter `:free` variant for question planning and follow-ups. Leave `BACKUP_MODEL` empty to use Groq for all LLM tasks. [Groq structured outputs](https://console.groq.com/docs/structured-outputs) · [OpenRouter free models](https://openrouter.ai/collections/free-models/)

A provider `429` starts a cooldown using `Retry-After`. Chat requests reserve capacity in a persistent quota ledger (`storage/provider-quota.db`) before dispatch, then record actual usage. Configure the `QUOTA_*` ceilings to match the account. These counters are conservative local limits; the provider remains authoritative. Every instance sharing an account must share the same storage ledger.

Online answer submission saves the answer and its evaluation job in one transaction. The interview screen polls for a targeted follow-up or the next core question after scoring, including after page reload. A single background worker resumes queued jobs on startup. Quota pauses retain answers and retry automatically; failed evaluations can be retried from the report screen. The online evaluator uses six dimensions (correctness, depth, relevance, concept coverage, practical understanding, clarity), exact answer evidence, and versioned reference IDs. Delivery confidence does not contribute to online technical scores. Uncertain references are marked for review.

`STT_PROVIDER=auto` selects Groq Whisper in online mode. Turbo handles the first pass and Large V3 selectively verifies uncertain speech. The candidate reviews the transcript before submission; raw and confirmed transcripts are stored separately. Resume upload requires cloud consent, which also discloses voice transfer. Raw audio is deleted by default. Browser speech synthesis reads questions aloud, and starting a recording cancels playback.

Implemented scope: resume upload/review, text and recorded-voice interviews, LiveKit WebRTC utterance capture, adaptive online follow-ups, cloud evaluation, resumable jobs, web/PDF reports, history and deletion. The remaining V4 roadmap includes fully streaming conversational TTS, Orpheus/Kokoro speech, neural VAD, production neural embeddings/cross-encoder reranking, and human-reviewed speech/scoring benchmarks. The bundled retrieval corpus uses independently authored references, BM25, signed subword hashing, RRF, and a deterministic technical-overlap reranker. This lightweight dense channel is operational but is not a BGE embedding model. Each cloud speech pass reserves requests and audio seconds in the persistent quota ledger before dispatch (separate per-model minute/hour/day windows). Local accounting ceilings follow the plan and provider limits remain authoritative. Do not interpret pipeline tests as achieved accuracy targets.

### Local LiveKit voice

Install and start Docker Desktop with its WSL 2 backend, then run `./scripts/start_realtime.ps1`. This starts a loopback-only LiveKit container plus the API on `8001` and web app on `5174`. Open `http://127.0.0.1:5174`, start an interview, and choose **Connect Live Voice**. Speak an answer and pause for approximately 1.2 seconds. Review the returned transcript and submit it; reconnect voice for the next question. **Read Question Aloud** uses the configured Piper/browser voice, and detected speech interrupts question playback. Disconnecting before transcription discards the in-memory utterance; the separate recorded-voice option remains available.

The local development container uses LiveKit's documented development credentials and must stay bound to loopback. Room tokens expire after 15 minutes, are restricted to the authenticated owner's interview, and allow only microphone publication. The in-process bridge subscribes only to that candidate, buffers 16kHz mono audio with bounded queues, and reuses the authenticated transcription API. The initial endpointing implementation uses audio energy, 200ms pre-roll, and a 1.2s silence window; Silero and multilingual interruption quality remain unvalidated. Browser microphone permission is required. See [LiveKit local development](https://docs.livekit.io/transport/self-hosting/local/) and [raw audio transport](https://docs.livekit.io/transport/media/raw-tracks/).

Reproduce the live transport check with `python scripts/smoke_realtime.py storage/synthetic-voice-smoke.wav` after supplying a generated test WAV and starting the app. This creates anonymous synthetic test records, publishes a real microphone track, verifies Groq transcription over the LiveKit data channel, then deletes its test account and artifacts. A synthetic WebRTC/Groq run succeeded on 2 December 2026; real-microphone quality and browser interruption benchmarks are pending.

For neural retrieval, run `python scripts/prepare_retrieval.py` once to download BGE-small-en-v1.5 and the MiniLM-L6 cross-encoder into project storage. Then set `RAG_BACKEND=neural`, or launch `./scripts/start_realtime.ps1 -NeuralRetrieval`. Both models execute on CPU with two threads, bounded batches, cached reference vectors, and serialized inference. Runtime model loading uses cached files only. BGE cosine retrieval is fused with BM25 using RRF, then the cross-encoder reranks the merged candidates. A real CPU smoke query retrieved the expected RAG-evaluation reference. This validates integration only; independently labeled retrieval recall remains pending. See [FastEmbed models](https://qdrant.tech/documentation/embeddings/fastembed/) and [cross-encoder reranking](https://qdrant.tech/documentation/fastembed/fastembed-rerankers/).

`TTS_ENGINE=groq` enables optional Orpheus English speech for questions up to 200 characters, with separate conservative quotas and cached WAV output. Longer questions or provider failures fall back to browser speech. The account owner accepted the Orpheus model terms, and a live anonymous greeting produced a 222,790-byte WAV on 2 December 2026. The local demo now uses Groq speech; `.env.example` keeps browser speech as its default. Use `python scripts/smoke_tts.py` to check account availability. Browser and Piper modes continue to work independently.

Validate the 500-row GT V2 structure with `python groundtruth/validate_gt.py`. Run a quota-bounded online development benchmark with `python evals/online_eval/run_gt_v2.py --split dev --limit 10`. The runner sends only the question, candidate answer, and rubric topics; expected scores, rationales, tags, tiers, and reference answers remain local. A three-row development smoke run before rubric calibration measured MAE `0.9375` and within-one agreement `68.75%`, below release targets; it is recorded as a failure-finding baseline, not a quality claim.

The benchmark checkpoints each completed row and exits cleanly on quota exhaustion. Repeat the same command after reset to continue. A checkpoint from another split or prompt version is rejected; choose a new output path after changing prompts. MAE and within-one agreement are reported with score coverage. Empty-answer/gate calibration and full held-out evaluation remain pending; the current runner selects nonempty answers explicitly.

Prompt `judge-v4.1` was tuned using those same three development cases, then measured MAE `0.50`, within-one agreement `83.33%`, and score coverage `100%` (18 dimension comparisons). This is an in-sample calibration result with no independent human validation. The run paused twice at the token ceiling and resumed from its JSONL checkpoint without repeating completed rows.

Run the reproducible live check after configuring `.env`:

```powershell
.\venv\Scripts\python.exe scripts\smoke_online.py
```

Latest live check on 2 December 2026: anonymous synthetic resume, three planned questions, one submitted text answer, asynchronous six-dimension judging, and early finish. Groq GPT-OSS 20B extracted the profile; Qwen3.8-27B planned questions (one schema repair); GPT-OSS 120B judged and generated coaching. Answer submission took `32.89 ms`, judging `3,300.03 ms`, and report building `4,943.47 ms`. The JSON report and `81,382`-byte PDF were produced with `used_mock=false`. This is a pipeline smoke test, not a scoring-quality benchmark.

## Switching providers in legacy mode

InterviewX configures `LLM_PROVIDER=mock` in `.env.example` ONLY for offline pipeline smoke testing (and stamps `"Generated with the mock provider - not a real evaluation"` on both PDF and web UI reports whenever mock output is used; `ALLOW_MOCK_FALLBACK=false` by default).

1. **Local Ollama (Recommended Free Privacy-First Stack):**
   ```env
   LLM_PROVIDER=ollama
   LLM_BASE_URL=http://localhost:11434
   LLM_MODEL_INTERVIEWER=qwen2.5:1.5b
   LLM_TIMEOUT_INTERVIEWER_S=30
   LLM_PROVIDER_JUDGE=ollama
   LLM_MODEL_JUDGE=llama3.2:3b
   LLM_TIMEOUT_JUDGE_S=90
   ALLOW_MOCK_FALLBACK=false
   PRIVACY_MODE=local
   LOCAL_LLM_HOSTS=localhost,127.0.0.1,::1
   ```
   When running the API inside Docker while Ollama runs on your Windows/macOS/Linux host:
   ```env
   LLM_BASE_URL=http://host.docker.internal:11434
   LOCAL_LLM_HOSTS=localhost,127.0.0.1,::1,host.docker.internal,ollama
   ```
2. **OpenAI-compatible Free Tier (e.g., Groq, OpenRouter, Together):**
   ```env
   LLM_PROVIDER=openai_compat
   PRIVACY_MODE=cloud
   LLM_BASE_URL=https://api.groq.com/openai/v1
   LLM_API_KEY=your-api-key
   LLM_MODEL_INTERVIEWER=llama-3.1-8b-instant
   LLM_MODEL_JUDGE=llama-3.1-8b-instant
   ALLOW_MOCK_FALLBACK=false
   ```
   When `PRIVACY_MODE=local`, `LOCAL_LLM_HOSTS` permits only loopback, private IPs, and internal Docker service hostnames (public FQDNs and online `edge-tts` are rejected). When `PRIVACY_MODE=cloud`, contact details (email, phone, candidate name) are redacted from resume text before outbound extraction calls.

## Deploying on Render (Free Tier)

InterviewX includes [render.yaml](render.yaml), [docker/render.Dockerfile](docker/render.Dockerfile), and [docs/DEPLOY_RENDER.md](docs/DEPLOY_RENDER.md) for deploying the API (`interviewx-api`) and static React frontend (`interviewx-web`) on Render with PostgreSQL (`DATABASE_URL`), **NVIDIA NIM** LLMs (`ONLINE_PROVIDER=nvidia`), **Deepgram** `Nova-3` STT + `Aura-2` TTS (`STT_PROVIDER=deepgram`, `TTS_ENGINE=deepgram`, with browser fallbacks), ephemeral upload cleanup (`EPHEMERAL_STORAGE=true`), and scheduled token-protected retention (`.github/workflows/retention-cron.yml`).

---

## Evaluation Benchmarks & Real-Model Measurements

### 1. Live End-to-End Text Interview on Local Ollama (Phase 11)

Measured on Windows 11 (`Ryzen 5 5600H`, `RTX 3050 Laptop 4 GiB VRAM`, `CUDA`, `ALLOW_MOCK_FALLBACK=false`):
- **Configuration:** `ollama` (`qwen2.5:1.5b` interviewer, `30s` timeout; `llama3.2:3b` judge, `90s` timeout, `num_ctx=4096`, `keep_alive=30m`), `5` planned text questions -> `8` submitted answers (with `3` adaptive follow-ups) on `evals/resume_eval/samples/01_genai_standard.pdf`, `0` mock calls (`used_mock=false`).
- **Results:** Resume upload/extraction `11,490.4 ms` (`7` skills), question planning `6,186.8 ms`, Report `role_fit_score=60` / `interview_score=61`, PDF `86,476` bytes (`mock_warning=null`), total `453.86s`.
- **`GET /api/v1/dev/metrics` stage timings (`ms`):** `upload` (`n=1`, P50/P95 `389.35`), `judge` (`n=8`, P50 `26,465.67`, P95 `62,542.7`), `report` (`n=1`, P50/P95 `31,969.13`). `convert` & `stt` (`n=0`, text-only run).

### 2. Judge Real-Model Telemetry & Human Ground Truth Status (`evals/judge_eval/`)

- **Human ground-truth evaluation (`human_dataset.jsonl`, `label_source="human"`):** **`not run`** (blocked on developer human task: fill `evals/judge_eval/label_sheet.csv` independently with two human raters and run `import_labels.py`). All 45 prior rows in `dataset.jsonl` are marked `"label_source": "synthetic"` and excluded from headline metrics.
- **Exploratory real-Ollama baseline (`bench_models.py --allow-synthetic-smoke-test --limit 9 --repeats 3`, `9` stratified synthetic rows x `3` repeats, `RTX 3050 CUDA`, saved in `evals/judge_eval/smoke_report.md`):**

| Model (`ollama`) | Rows x Repeats | Spearman (C / D / R, vs synthetic) | Within-1 | Repeat SD | Schema Valid | Injection Fail | P50 / P95 (s) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen2.5:1.5b` | 9 x 3 | 0.4743 / 0.5710 / 0.5662 | 74.07% | 0.0175 | 100.0% | 1 | 10.421 / 13.438 | 1205 MB |
| `llama3.2:3b` | 9 x 3 | 0.6736 / 0.5692 / 0.7046 | 77.78% | 0.0349 | 100.0% | 1 | 13.901 / 19.991 | 2325 MB |
| `qwen3:1.7b` | 9 x 3 | 0.8148 / 0.6937 / 0.7707 | 77.78% | 0.2875 | 85.19% | 0 | 12.853 / 45.977 | 2325 MB |

- *Status:* Pipeline smoke telemetry only. No human-validation target is claimed met until real dual-human labels (`human_dataset.jsonl`) and Package G ablations (`--anchors 10`, `--per-dimension`, optional `nomic-embed-text` topic coverage or `openai_compat` cloud comparison) are executed.

### 3. Resume Extraction Eval (`evals/resume_eval/run_eval.py`)

Evaluated deterministically across **10 adversarial & multi-format resumes**:
- **Normalized Skills Recall:** `1.0` (`57 / 57` expected skills across 9 text-extractable resumes); `10_scanned_image_only.pdf` rejected cleanly with `UNREADABLE_RESUME`.

### 4. Voice STT & TTS (`evals/voice_eval/bench_stt.py`, `report.md`)

- **Real 8-clip developer microphone benchmark (`evals/voice_eval/clips/`):** **`not run`** (blocked on developer human task: 8 mic WAV/WebM recordings + exact `.txt` transcripts).
- **Pipeline smoke benchmark on `5` synthesized Windows SpeechSynthesizer WAVs (`faster-whisper 1.2.1`, warm CPU `int8`, non-PII domain vocab + `condition_on_previous_text=False`):**
  - `tiny`: WER `0.1098`, domain-term accuracy `0.95`, RTF `0.2030`, est 2-min `24.36s`, P50/P95 `1.7959s / 3.1370s`
  - `base` (selected default): WER `0.0993`, domain-term accuracy `1.00`, RTF `0.4175`, est 2-min `50.10s` (`< 60s`), P50/P95 `3.7823s / 6.0843s`
  - `small`: WER `0.0639`, domain-term accuracy `1.00`, RTF `0.9140`, est 2-min `109.68s` (exceeds 60s budget), P50/P95 `8.1822s / 11.8210s`

---

## UI Screenshots & Walkthrough

Captured during Playwright E2E execution against live FastAPI (`MockProvider`) and Vite servers:

| Desktop Landing | Desktop Report | Mobile Room/Report |
| :---: | :---: | :---: |
| ![Desktop Landing](docs/screenshots/desktop_landing.png) | ![Desktop Report](docs/screenshots/desktop_report.png) | ![Mobile Viewport](docs/screenshots/mobile_report.png) |

See [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) for a step-by-step **5-Minute Demo Script**.

---

## Privacy, Security, and Known Limitations

- **Security & Ethics Verification:** Every row of the Section 15 security checklist is tracked in [docs/SECURITY_CHECKLIST.md](docs/SECURITY_CHECKLIST.md) (Argon2 + JWT, IDOR owner guards, 10s isolated upload parser subprocess, XML prompt delimiter isolation, `slowapi` rate limiting + daily guest cap, CSP/security headers, 30-day retention purge runner `python -m app.services.retention`, `bandit` clean, `pip-audit` clean, `npm audit` clean).
- **Known Limitations:**
  1. **Delivery confidence is a proxy:** Voice confidence (`1..5`) is derived deterministically from speaking pace, long pauses, filler words, hedge phrases, and latency — it is not a psychological measure. In text-only mode, Confidence is `N/A` and its rubric weight is redistributed across Depth, Clarity, and Relevance.
  2. **Small local models vs larger models:** Lightweight local models (`1.5B–3B`) judge technical nuance less reliably than larger models; always re-run `evals/judge_eval/run_eval.py` before switching production providers.
  3. **Practice feedback only:** Scores and reports carry the disclaimer `"Practice feedback only. Not a hiring decision."`
  4. **Local host verification & pending human tasks:** Docker Desktop is not installed on the authoring Windows machine (`docker --version` unavailable), so `docker compose up --build` and remote GitHub Actions (`.github/workflows/ci.yml`) are **`not run`** on this machine. Optional Package J (Nexus LiveKit worker client) is **`not started`** per Addendum A because it gates on passing Package G against dual-human labels.

---

## Testing & Verification Commands

```powershell
# Lint & static types
.\venv\Scripts\ruff.exe check .
.\venv\Scripts\mypy.exe apps/api/app

# Unit, integration, and security tests with coverage gate (>= 75%)
.\venv\Scripts\pytest.exe tests/ -v --cov=apps/api/app --cov-fail-under=75

# Security scans
.\venv\Scripts\bandit.exe -r apps/api/app -ll
.\venv\Scripts\pip-audit.exe --progress-spinner=off

# Frontend build & Playwright desktop + mobile E2E
cd apps\web
npm run typecheck
npm run build
npm audit
npx playwright test
```

## Repository cleanup

The unused CodeMentor fine-tuning study, old backend, experimental voice worker, and Streamlit demo were removed from this repository at the owner's request. A verified local ZIP backup was created outside the project before removal. The active application is in `apps/api` and `apps/web`; container builds use the Dockerfiles under `docker/`. Root `requirements.txt` installs only active runtime dependencies. Current datasets, evaluation scripts, tests, model caches, credentials, and interview data are retained.
