# System Architecture — SentinelAI

```mermaid
flowchart LR
  subgraph Sources["Video & Sensor Inputs"]
    CAM["Webcam / File / RTSP"]
    ESP["ESP32 PIR + Ultrasonic\n(HTTP X-Device-Key / MQTT)"]
    SIM["UI Sensor Simulator\n(tagged is_simulated=true)"]
  end

  subgraph Capture["Capture Thread (per camera)"]
    Q["Bounded Queue\n(drop oldest frame)"]
    RB["Ring Buffer\n(5s pre / 10s post)"]
  end

  subgraph Vision["Inference Thread (Pluggable Interfaces)"]
    DET["YOLO11n Detector"]
    TRK["ByteTrack (LAPJV 2-stage)"]
    POSE["YOLO11n-Pose"]
    HANDS["MediaPipe Hands\n(person crops)"]
    FACE["MediaPipe Face\n(no ID / no emotion)"]
    WPN["Weapon Detector\n(custom or COCO proxy + 8/12 vote)"]
    ACT["Action Recognizer"]
    ANO["LSTM Autoencoder\n(adaptive threshold)"]
  end

  subgraph Events["Event & Evidence Engine"]
    RULE["Rule Engine\n(14 configurable rules)"]
    FUS["Sensor Fusion\n(Rules / RF)"]
    ALR["Alert Manager\n(cooldown + cross-cam corr)"]
    EVI["Evidence Manager\n(JPG + H.264 MP4 + SHA-256)"]
  end

  DB[("SQLite via SQLAlchemy\n(13 tables, WAL mode)")]
  API["FastAPI REST + WebSockets"]
  UI["React + Vite + Tailwind v4\nControl Room (10 pages)"]

  CAM --> Q --> DET --> TRK --> POSE --> HANDS --> FACE --> WPN --> ACT --> ANO --> RULE
  ESP --> API
  SIM --> API
  API --> DB
  RULE --> FUS --> ALR --> DB
  RB --> EVI
  ALR --> EVI --> DB
  ALR --> API --> UI
```

## Key Design Decisions
- **Thread isolation:** Capture, inference, and web serving run separately so a slow model never freezes video frames.
- **Common interfaces (`backend/app/vision/base.py`):** Every model implements an abstract base class and reports honest `ModelHealth` (`ready` / `proxy` / `unavailable` / `error`).
- **Privacy by design:** Face module explicitly disables blendshapes and identity embeddings; reports `not visible` for small/blurred crops; global face blur toggle in UI/config.
- **Integrity:** Every evidence clip is SHA-256 hashed and encoded via bundled `imageio-ffmpeg` (`libx264`, `yuv420p`, `+faststart`) for native browser playback.
