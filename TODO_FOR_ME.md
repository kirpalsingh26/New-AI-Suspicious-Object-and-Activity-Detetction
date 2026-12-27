# TODO For Me (Manual Items Needed Later)

Because this project was built without inventing credentials or downloading gated datasets automatically, these items require your action:

1. **Weapon Dataset Download & Training (`ml/models/weapons.pt`):**
   - Right now `ml/models/weapons.pt` does **not** exist, so SentinelAI runs in **`coco_proxy`** mode (only `knife`, `scissors`, `baseball bat` — zero `handgun`, `long gun`, `stick`, or `axe`).
   - **Verified CC BY 4.0 YOLO datasets (manual download or free account API key required):**
     1. **Roboflow Universe — Yolo Weapon Detection** (`weapon-detect-qbsiw/yolo-weapon-detection`, CC BY 4.0): rifles, handguns, knives. https://universe.roboflow.com/weapon-detect-qbsiw/yolo-weapon-detection
     2. **Roboflow Universe — Weapon Detection using YOLOv8** (`weopon-detection/weapon-detection-using-yolov8`, CC BY 4.0): handguns, shotguns/rifles, knives. https://universe.roboflow.com/weopon-detection/weapon-detection-using-yolov8
     3. **Roboflow Universe — Weapon Detection (`yolo-otbw9/weapon-detection-o4mdd`, CC BY 4.0):** includes multi-class items such as handguns, knives, rifles, and axes. https://universe.roboflow.com/yolo-otbw9/weapon-detection-o4mdd
     4. **Kaggle — Weapon Detection | Gun Detection Dataset** (`dataclusterlabs`, CC BY 4.0, 3,500+ images, YOLO/COCO/VOC): https://www.kaggle.com/datasets/dataclusterlabs/weapon-detection-gun-detection-dataset
   - **Download steps:**
     1. Create a free Roboflow (or Kaggle) account, open the dataset above, choose **Download Dataset → YOLOv11 format → ZIP**.
     2. Unzip into `Dataset/weapons/` (keep frames from the same video strictly in the same split!).
     3. Add **hard negatives** (images of people holding **phone, pen, bottle, umbrella, remote, empty hand**) into `Dataset/weapons/train/images/` (and `val/images/`) with **empty `.txt` label files** in `labels/`.
     4. Add any missing classes (`scissors`, `bat`, `stick`, `axe`) using toy/replica staged frames labelled in YOLO format.
   - **Train locally on Apple M4 Pro (MPS)** — saves `ml/models/weapons.pt` without touching `yolo11n.pt`:
     ```bash
     .venv/bin/python ml/train/train_weapons_yolo.py --data Dataset/weapons/data.yaml --device mps --epochs 60 --imgsz 640 --batch 16
     ```
     Or train on Colab GPU using `ml/train/colab_training.ipynb` and download `best.pt` → `ml/models/weapons.pt`.
   - Real per-class precision/recall/mAP on the held-out test split is written to `docs/weapons_eval.json`.

2. **Gemini Live Smoke Test:**
   - Add `GEMINI_API_KEY=<your-key>` to `.env` to run the live smoke test (`tests/test_gemini_verifier.py -k test_real_gemini_smoke_call`) and enable the verifier in **Settings**.

3. **Full VisDrone2019-DET Training (optional upgrade from 1-epoch test):**
   - Use `ml/train/visdrone_colab.ipynb` on Colab GPU (80 epochs, `imgsz=960`, early stopping `patience=15`), then save `best.pt` → `ml/models/visdrone.pt`.

4. **Violence / Abandoned-Object Datasets:**
   - RWF-2000 / UCF-Crime (violence) and ABODA / PETS 2006 (abandoned object) if training `ml/models/violence_model.pt`.

5. **Normal Surveillance Sequences for LSTM Autoencoder:**
   - Export normal camera feature rows (`person_count,mean_speed,max_speed,weapon_count,raised_hands_count`) to CSV and run `ml/train/train_anomaly_lstm.py --csv data/normal_features.csv`.

6. **Physical ESP32 Hardware (optional):**
   - Wire HC-SR501 PIR, HC-SR04 ultrasonic (with 5V→3.3V divider on ECHO), buzzer, and LED per `firmware/esp32/WIRING.md`, and flash `firmware/esp32/sentinel_node.ino`.

7. **Security before deployment:**
   - Change default dev passwords, `SECRET_KEY`, and `ESP32_DEVICE_KEY` in `.env`.
