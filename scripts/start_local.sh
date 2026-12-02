#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
API_PORT="${API_PORT:-8000}"
WEB_PORT="${WEB_PORT:-5173}"

export CORS_ORIGINS="${CORS_ORIGINS:-http://localhost:${WEB_PORT},http://127.0.0.1:${WEB_PORT}}"
export VITE_API_PROXY_TARGET="http://127.0.0.1:${API_PORT}"

mkdir -p "$REPO_ROOT/storage"

cd "$REPO_ROOT"
python scripts/migrate.py
uvicorn app.main:app --app-dir "$REPO_ROOT/apps/api" --host 127.0.0.1 --port "$API_PORT" &
API_PID=$!
trap 'kill "$API_PID" >/dev/null 2>&1 || true' EXIT

cd "$REPO_ROOT/apps/web"
npm run dev -- --host 127.0.0.1 --port "$WEB_PORT"
