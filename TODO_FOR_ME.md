# TODO For Me (Manual Items Needed Later)

Because this project was built without inventing credentials, fake metrics, or downloading gated datasets automatically, these items require your action:

1. **Weapon Object Model — Download, Clean, & Train (`ml/models/weapons.pt`):**
   - Right now `ml/models/weapons.pt` does **not** exist, so SentinelAI runs in **`coco_proxy`** mode (only `knife`, `scissors`, `baseball bat` — **zero** `handgun`, `long_gun`, or `axe`). Because COCO `yolo11n.pt` has no firearm class, a dark handgun in hand can be misclassified as `"cell phone"`.
   - **Exact 6 target classes:** `handgun`, `long_gun`, `knife`, `scissors`, `bat`, `axe`.
   - **Hard negatives to include:** `phone`, `remote`, `pen`, `bottle`, `umbrella`, `tool`, `empty hand`.
   - **Verified CC BY 4.0 YOLO datasets (manual download or free account API key required):**
     1. **Roboflow Universe — Yolo Weapon Detection** (`weapon-detect-qbsiw/yolo-weapon-detection`, CC BY 4.0): rifles, handguns, knives. https://universe.roboflow.com/weapon-detect-qbsiw/yolo-weapon-detection
     2. **Roboflow Universe — Weapon Detection using YOLOv8** (`weopon-detection/weapon-detection-using-yolov8`, CC BY 4.0): handguns, shotguns/rifles, knives. https://universe.roboflow.com/weopon-detection/weapon-detection-using-yolov8
     3. **Roboflow Universe — Weapon Detection (`yolo-otbw9/weapon-detection-o4mdd`, CC BY 4.0):** handguns, knives, rifles, battleaxes. https://universe.roboflow.com/yolo-otbw9/weapon-detection-o4mdd
     4. **Kaggle — Weapon Detection | Gun Detection Dataset** (`dataclusterlabs`, CC BY 4.0, 3,500+ images, YOLO/COCO/VOC): https://www.kaggle.com/datasets/dataclusterlabs/weapon-detection-gun-detection-dataset
   - **Steps:**
     1. Download ZIPs (YOLOv11 format) into folders like `Dataset/raw_weapons_1/`, `Dataset/raw_weapons_2/`.
     2. Put hard-negative photos (`phone`, `remote`, `pen`, `bottle`, `umbrella`, `tool`, `empty hand`) into `Dataset/hard_negatives/`.
     3. Clean, remap to the exact 6 classes, deduplicate (SHA-256 + perceptual ahash), and split strictly by source prefix:
        ```bash
        .venv/bin/python ml/data/prepare_weapons_dataset.py \
          --sources Dataset/raw_weapons_1 Dataset/raw_weapons_2 \
          --hard-negatives Dataset/hard_negatives \
          --out Dataset/weapons_clean
        ```
     4. Train locally on Apple M4 Pro (MPS) — saves `ml/models/weapons.pt` without touching `yolo11n.pt`, and writes real per-class P/R/F1/mAP + confusion matrix to `docs/weapons_eval.json`:
        ```bash
        .venv/bin/python ml/train/train_weapons_yolo.py \
          --data Dataset/weapons_clean/data.yaml \
          --device mps --epochs 60 --imgsz 640 --batch 16
        ```
        Once `ml/models/weapons.pt` is saved, confident weapon detections automatically override overlapping COCO `"cell phone"` / `"remote"` detections on the same object.

2. **Action Model — Record Labelled Clips & Train (`ml/models/action_model.pt`):**
   - Separate pose+weapon GRU model for: `normal`, `punching`, `slapping`, `kicking`, `stabbing`, `shooting_pose`.
   - All 6 classes are currently **disabled** (`0` local clips). RWF-2000 cannot train these classes because it only labels violent vs non-violent.
   - Follow **`docs/ACTION_DATA_NEEDED.md`** to record safe staged clips (toy/replica objects, consenting participants, plus normal phone & waving clips) and run `ml/train/train_action_classifier.py`.

3. **Gemini Live Smoke Test:**
   - Add `GEMINI_API_KEY=<your-key>` to `.env` to run the live smoke test (`tests/test_gemini_verifier.py -k test_real_gemini_smoke_call`) and enable the verifier in **Settings**.

4. **Full VisDrone2019-DET Training (optional upgrade from 1-epoch test):**
   - Use `ml/train/visdrone_colab.ipynb` on Colab GPU (80 epochs, `imgsz=960`, early stopping `patience=15`), then save `best.pt` → `ml/models/visdrone.pt`.

5. **Normal Surveillance Sequences for LSTM Autoencoder:**
   - Export normal camera feature rows (`person_count,mean_speed,max_speed,weapon_count,raised_hands_count`) to CSV and run `ml/train/train_anomaly_lstm.py --csv data/normal_features.csv`.

6. **Physical ESP32 Hardware (optional):**
   - Wire HC-SR501 PIR, HC-SR04 ultrasonic (with 5V→3.3V divider on ECHO), buzzer, and LED per `firmware/esp32/WIRING.md`, and flash `firmware/esp32/sentinel_node.ino`.

7. **Security before deployment:**
   - Change default dev passwords, `SECRET_KEY`, and `ESP32_DEVICE_KEY` in `.env`.
