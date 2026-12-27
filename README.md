# SentinelAI — AI Smart Surveillance & Suspicious Activity Detection System

Full-stack, privacy-aware smart surveillance system built with **Ultralytics YOLO11**, **ByteTrack**, **MediaPipe Tasks (Hands & Face)**, **PyTorch LSTM Autoencoder**, **FastAPI + WebSockets**, **SQLite/SQLAlchemy**, **React + Vite + TypeScript + Tailwind v4**, and **ESP32 (Arduino)**.

> **Honesty policy:** No hard-coded detections, no random confidence scores, and no invented accuracy metrics. Missing custom models are clearly marked **`proxy`** or **`unavailable`** in the UI and API.

## Quick Start (One Command)

```bash
chmod +x scripts/start.sh
./scripts/start.sh
```

- **Dashboard:** http://localhost:5173
- **API Docs:** http://127.0.0.1:8000/docs
- **Default dev logins** (configured in `.env` from `.env.example`):
  - Admin: `admin` / `admin12345`
  - Operator: `operator` / `operator12345`
  - Viewer: `viewer` / `viewer12345`

## Fresh Setup From Scratch

1. **Backend (Python 3.12 via `uv`):**
   ```bash
   uv venv --python 3.12 .venv
   uv pip install --python .venv/bin/python -r backend/requirements.txt
   cp .env.example .env
   ```
   *(Pretrained weights `yolo11n.pt`, `yolo11n-pose.pt`, `hand_landmarker.task`, and `face_landmarker.task` are placed in `ml/models/`.)*

2. **Frontend (Node.js):**
   ```bash
   cd frontend && npm install && cd ..
   ```

3. **Run tests:**
   ```bash
   PYTHONPATH=backend .venv/bin/pytest tests/ -v
   cd frontend && npm run build
   ```

4. **Start the app:**
   ```bash
   ./scripts/start.sh
   ```

## Folder Structure
```text
backend/app/{api,core,db,schemas,services}
backend/app/vision/{sources,detect,track,pose,hands,face,weapons,actions,anomaly}
backend/app/events/{rules,fusion,evidence,alerts}
frontend/src/{pages,components,hooks,api}
firmware/esp32/          # sentinel_node.ino + WIRING.md
ml/{data,train,evaluate,models}
config/settings.yaml     # all thresholds, cooldowns, retention, model paths (editable in UI)
tests/                   # unit + API tests
docs/                    # ARCHITECTURE, DATASETS, DEMO_SCRIPT, LIMITATIONS
scripts/start.sh         # one-command launcher
```

## Documentation
- [Architecture Diagram](docs/ARCHITECTURE.md)
- [Datasets & VisDrone Inspection](docs/DATASETS.md)
- [Demo Script](docs/DEMO_SCRIPT.md)
- [Known Limitations](docs/LIMITATIONS.md)
- [ESP32 Wiring Guide](firmware/esp32/WIRING.md)
- [Manual TODOs](TODO_FOR_ME.md)
