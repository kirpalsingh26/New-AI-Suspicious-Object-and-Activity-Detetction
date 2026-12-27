# Known Limitations (Honest Status)

1. **Custom weapon detector not yet trained:** `ml/models/weapon_detector.pt` is absent because no labeled 7-class weapon dataset was provided. The system transparently runs in **`proxy`** mode using COCO classes (`knife`, `scissors`, `baseball bat`) only. `handgun`, `long gun`, `stick or rod`, and `axe` require training `ml/train/train_weapon_yolo.py` on a verified YOLO dataset with hard negatives.
2. **Violence / fighting clip classifier not trained:** `ml/models/violence_model.pt` is absent; `possible_punch_slap`, `possible_fight`, and `possible_robbery` use multi-signal pose/wrist/proximity heuristics and always label alerts `"Possible ..."` for human review.
3. **LSTM Autoencoder anomaly model not trained:** `ml/models/anomaly_lstm.pt` is absent until normal camera feature sequences are recorded and trained via `ml/train/train_anomaly_lstm.py`.
4. **No physical ESP32 attached:** Firmware and wiring diagram are complete; hardware tests use the clearly badged `SIMULATED` endpoint (`POST /api/sensors/simulate`).
5. **Random Forest sensor fusion:** Currently uses rule-based fusion until real labeled sensor+video readings exist to train `ml/train/train_sensor_fusion_rf.py`.
6. **Accuracy & false-alarms-per-hour metrics:** Not yet measured on a held-out labeled dataset (see `TODO_FOR_ME.md`). No numbers were invented.
7. **1-hour soak test:** Not executed during this single-run build session; recommend running against a looping video before final submission.
8. **Camera calibration:** Without per-camera pixel-to-meter calibration, speeds use uncalibrated body-heights per second (`h/s`).
9. **Face covering heuristic:** Without a dedicated mask classifier, lower-face occlusion is inferred only when pose sees eyes while the MediaPipe face mesh fails on a sharp, large head crop; otherwise it honestly reports `not visible`.
10. **MPS GPU inside sandboxed shells:** Verified `torch 2.16.0` on CPU inside this agent's sandbox; on your macOS terminal outside the sandbox, `device: "auto"` automatically picks Apple Silicon **MPS** GPU.
