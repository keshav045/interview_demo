# Deploying InterviewX on Render (Free Tier)

InterviewX includes [render.yaml](../render.yaml) and [docker/render.Dockerfile](../docker/render.Dockerfile) preconfigured for **NVIDIA NIM** (LLMs) + **Deepgram** (`Nova-3` STT + `Aura-2` TTS) on Render's 512 MB free Docker web service + free static site CDN.

## Architecture on Render
- **`interviewx-api`**: Docker Web Service (`runtime: docker`, `plan: free`) using `requirements/hosted.txt` (omits heavy local ML wheels like `faster-whisper`, `fastembed`, and `livekit`), running `alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000}`.
- **`interviewx-web`**: Static Site (`apps/web`) built via Vite, with SPA rewrite (`/* -> /index.html`) and `VITE_API_BASE_URL` automatically wired from `interviewx-api`.
- **PostgreSQL**: Managed external Postgres (`DATABASE_URL`), such as Neon, Supabase, or Render PostgreSQL. Both `postgres://` and `postgresql://` URLs are supported, and quota tracking stores buckets in Postgres when `DATABASE_URL` is non-SQLite.
- **Voice & Disk Behavior in Hosted Mode**:
  - `EPHEMERAL_STORAGE=true` deletes uploaded resume PDFs/DOCX immediately after text extraction (`cleaned_text` and `profile_json` stay in Postgres); PDF evaluation reports regenerate dynamically from stored `report_json` if `/tmp` resets.
  - `STT_PROVIDER=deepgram` (`DEEPGRAM_STT_MODEL=nova-3`, multilingual code-switching + PII-safe domain keyterms); raw uploaded audio is deleted right after transcription unless opted in, with automatic fallback to typed input if unreachable. (`STT_PROVIDER=browser` is also supported for zero-key browser `SpeechRecognition` dictation.)
  - `TTS_ENGINE=deepgram` (`DEEPGRAM_TTS_MODEL=aura-2-thalia-en`, up to 2,000 chars WAV) with automatic browser `window.speechSynthesis` fallback.
  - `LIVEKIT_ENABLED=false` hides real-time WebRTC voice (which requires UDP ports not available on Render Web Services).

## Default & Selectable Cloud Providers (`ONLINE_PROVIDER`)
[render.yaml](../render.yaml) defaults to **`nvidia` + `deepgram`** (neither requires OpenAI, Gemini, OpenRouter, or Groq keys):

| Role | Provider | Default Model | Override Env Var |
| --- | --- | --- | --- |
| Extraction (`fast`) | NVIDIA NIM | `meta/llama-3.1-8b-instruct` | `ONLINE_MODEL_FAST` |
| Interviewer (`interviewer`) | NVIDIA NIM | `meta/llama-3.1-8b-instruct` | `ONLINE_MODEL_INTERVIEWER` |
| Judge & Coach (`judge`) | NVIDIA NIM | `meta/llama-3.3-70b-instruct` | `ONLINE_MODEL_JUDGE` |
| Voice STT | Deepgram | `nova-3` | `DEEPGRAM_STT_MODEL` |
| Question TTS | Deepgram | `aura-2-thalia-en` | `DEEPGRAM_TTS_MODEL` |

Other built-in `ONLINE_PROVIDER` choices (`groq`, `openrouter`, `gemini`) remain configurable via env vars if desired.

## Steps to Deploy
1. Create a free PostgreSQL database (for example on **Neon** or **Supabase**, which do not expire after 30 days) and copy its connection string.
2. Get free developer keys (no credit card required for free starter quotas):
   - **NVIDIA NIM (`NVIDIA_API_KEY`)** from [build.nvidia.com](https://build.nvidia.com/)
   - **Deepgram (`DEEPGRAM_API_KEY`)** (`$200` starter credit) from [console.deepgram.com](https://console.deepgram.com/)
3. Push this branch to GitHub, then in **Render Dashboard** choose **New + -> Blueprint** and select the repository.
4. Supply the prompted secret values (`DATABASE_URL`, `NVIDIA_API_KEY`, `DEEPGRAM_API_KEY`).
5. Verify after deploy:
   - `GET https://<your-api>.onrender.com/healthz` -> `{"status":"ok","env":"prod",...}`
   - `GET https://<your-api>.onrender.com/readyz` -> `{"status":"ready","database":"ok","llm_provider":"nvidia"}`
6. *(Optional daily purge)* Add `INTERVIEWX_API_URL` and `RETENTION_CRON_TOKEN` (copy generated value from Render) to GitHub repository secrets to activate `.github/workflows/retention-cron.yml`.
