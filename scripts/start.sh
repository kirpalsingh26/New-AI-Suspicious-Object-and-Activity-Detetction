#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "Created .env from .env.example"
fi

if [ ! -d ".venv" ]; then
  echo "Python venv (.venv) not found. Please follow README.md setup first."
  exit 1
fi

cleanup() {
  echo ""
  echo "Stopping SentinelAI services..."
  kill "${BACK_PID:-}" "${FRONT_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "Starting FastAPI backend on http://127.0.0.1:8000 ..."
PYTHONPATH="$ROOT_DIR/backend" "$ROOT_DIR/.venv/bin/uvicorn" app.main:app --host 127.0.0.1 --port 8000 &
BACK_PID=$!

echo "Starting React/Vite frontend on http://localhost:5173 ..."
(cd "$ROOT_DIR/frontend" && npm run dev) &
FRONT_PID=$!

echo ""
echo "===================================================="
echo " SentinelAI is running!"
echo " Dashboard : http://localhost:5173"
echo " API Docs  : http://127.0.0.1:8000/docs"
echo " Press Ctrl+C to stop both services."
echo "===================================================="
wait
