# SentinelAI — Smart Surveillance & Suspicious Activity Detection (v1.0)

Local-first AI surveillance system built with **FastAPI**, **React + TypeScript + Vite + Tailwind**, **Ultralytics YOLO (detection & pose)**, **ByteTrack**, **MediaPipe (hands & face)**, **SQLite (SQLAlchemy)**, optional **Gemini second-stage verification**, and **ESP32 sensor fusion firmware**.

> **Honesty note:** No detections, confidence scores, or accuracy metrics are faked. Untrained models report `unavailable` / `not trained`, simulated hardware readings are explicitly labelled `is_simulated=true`, and remote AI timeouts show `AI review unavailable`.

---

## Quick Start (One Command)

### Prerequisites
- Python **3.12** (venv at `.venv/`)
- Node.js **18+** and `npm`

### First-Time Setup
```bash
cp .env.example .env
# Edit .env with your local ADMIN_PASSWORD (and optional GEMINI_API_KEY)
```

### Start Both Backend & Frontend
```bash
./scripts/start.sh
```
- **Dashboard:** http://localhost:5173
- **API Docs (OpenAPI):** http://127.0.0.1:8000/docs

---

## Architecture

```mermaid
flowchart LR
    CAM["Camera / Video / Photo<br/>(Webcam, RTSP, MP4, JPG/PNG/WEBP)"] --> CAP["Capture Worker<br/>(bounded queue, drop old frames)"]
    CAP --> DET["YOLO Detect + ByteTrack<br/>(CCTV or Aerial VisDrone)"]
    DET --> POSE["Pose, Hands & Face<br/>(on person crops; no ID/emotion)"]
    POSE --> WPN["Weapon Detector + Hand Crops<br/>(override cell phone overlap)"]
    WPN --> GRP["One Weapon per Person<br/>(summed votes, 3s live hysteresis)"]
    GRP --> RULES["Event Rules & Fusion<br/>(zones, schedules, ESP32 sensors)"]
    ESP["ESP32 / Simulated Sensors<br/>(PIR, HC-SR04, Buzzer, LED)"] --> RULES
    RULES --> ALERTS["AlertManager + SQLite<br/>(cooldown, SHA-256 evidence)"]
    ALERTS -. "Optional async" .-> GEM["Gemini Second-Stage Verifier<br/>(off by default, face blur)"]
    ALERTS --> API["FastAPI REST + WebSockets"]
    API --> UI["React + Vite + Tailwind UI<br/>(IST timestamps, ErrorBoundary)"]
```

---

## Key Features
- **Live Surveillance:** Webcam, RTSP/IP camera, uploaded video, and per-camera **Aerial (drone)** mode.
- **Photo Analysis:** Dedicated photo-only UI (hides video controls), validation for HEIC/corrupt/empty/20 MB/40 MP files, and text-only Photo Report.
- **One Weapon per Person:** Confidence-weighted voting across frames/crops (`Gun`, `Knife`, or `Weapon - needs review`), 3-second hysteresis in live mode, 10-frame dual-hand exception, replay-safe, synced across video box, alerts, report, PDF, and CSV (losing labels kept only in the raw debug list).
- **A-B Loop & Controls:** Single-frame hold, `0.1x–1x` speed, `I`/`O`/`L`/`Space` hotkeys, up to `4x` zoom/pan, zero duplicate alerts on loop.
- **4-Pass Deep Analysis (uploaded videos):** Every frame at `imgsz=960` + hand crops + `shot_detector.py` + optional blind Gemini review + in-memory evidence timeline (no image files saved).
- **Incidents & Evidence:** H.264 clip + SHA-256 hash, **snapshot policy** (snapshots saved for uploaded videos only, *never* for live cameras), operator review (`verified` / `false_alarm` / `unresolved`).
- **Reports:** Full-width text-only report below the video + **CSV** and **PDF** downloads (no images).
- **Hardware:** ESP32 Arduino firmware (`firmware/esp32/`), interactive wiring diagram, and clearly labelled simulated sensor support (`is_simulated=true`).
- **Privacy & Security:** `.env` git-ignored, zero API keys in repo/history, role-based JWT auth, optional face blur, no face identity recognition or emotion/gender/race/intent inference.

---

## Real Measured Weapon Model Metrics

Two custom `YOLO11s` checkpoints are included/evaluated locally:

1. **`ml/models/weapons_v2.pt`** — trained 20 epochs on `6,168` unique CC BY 4.0 images (`docs/weapons_eval_v2.json`), evaluated on an **untouched 950-image held-out test set** (`1,026` instances):
   - **Overall:** `mAP@50 = 0.5512`, `mAP@50-95 = 0.3456`, `P = 0.6725`, `R = 0.5314`, `F1 = 0.5937`
   - Per class (`mAP@50`): `long_gun = 0.7759`, `handgun = 0.7738`, `bat = 0.6436`, `knife = 0.5282`, `axe = 0.4052`, `scissors = 0.1807` (weak — only 25 train instances)
   - `stick_rod`: untrained (`0` training images)
2. **`ml/models/weapons_retrained.pt`** *(currently active in `config/settings.yaml`)* — selected after side-by-side comparison on `Video-42592.mp4` (`469` frames, every 3rd frame): `Gun: 14.41` vs `Knife: 1.92` (`60%` best confidence), whereas `weapons_v2.pt` scored `Knife: 4.24` vs `Gun: 1.75` on that dark close-up clip.

---

## Tests
```bash
# Backend (75 passed, excl. live network Gemini smoke test)
PYTHONPATH=backend .venv/bin/pytest tests/ --ignore=tests/test_gemini_verifier.py -v

# Frontend (4 test files, 6 passed) + typecheck + build
cd frontend && npm test && npx tsc --noEmit && npm run build
```

---

## Known Limitations
- Multi-class action model (`punching`, `slapping`, `kicking`, `pushing`, `stabbing`, `shooting_pose`) is **not trained** (`enabled_classes: []`) until labelled clips are supplied.
- LSTM anomaly autoencoder is **unavailable** until trained on site-specific normal baseline sequences.
- Hardware sensor readings are **simulated** (`is_simulated=true`) until physical ESP32 hardware is wired.
- `weapons_v2.pt` has weak `scissors` (`25` train instances) and missing `stick_rod` (`0` images), and shows domain gap on dark close-up handgun video.
- Gemini second-stage verification depends on external API uptime and returns `"AI review unavailable"` on timeouts or rate limits.
- Tracked IDs are not guaranteed unique people.

See [docs/FINAL_STATUS.md](docs/FINAL_STATUS.md) for the full page-by-page verification matrix and [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) for the 5-minute walkthrough.
