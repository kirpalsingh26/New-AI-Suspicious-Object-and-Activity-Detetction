# Action Model Training Data Needed (`PoseWeaponGRU`)

The action classifier (`backend/app/vision/actions/recognizer.py`) is **separate from the weapon object detector** (`ml/models/weapons.pt`). It consumes 16-frame sequences of normalized 17-keypoint COCO pose coordinates **plus** linked weapon flags (`firearm`, `sharp`, `blunt`).

## Why RWF-2000 Cannot Train These Classes
RWF-2000 only provides **binary** clip labels (`Fight` vs `NonFight`). It does **not** label which specific action happened inside a clip, so it cannot distinguish `punching`, `slapping`, `kicking`, `stabbing`, or `shooting_pose`, nor verify whether a weapon was present (`bare hands` vs armed).

## Current Status of All 6 Classes
All 6 classes currently have **0 local labelled clips** and are therefore **explicitly disabled** (`enabled_classes: []` in `config/settings.yaml`, `ml/models/action_model.pt` does not exist):

| Class | Local Clips | Status | Weapon Rule |
|---|---|---|---|
| `normal` | 0 | **Disabled** (model untrained) | Baseline negatives (walking, waving, holding phone, bottle, pen, umbrella) |
| `punching` | 0 | **Disabled** | Labeled **"Possible Punching (bare hands)"** if no weapon linked |
| `slapping` | 0 | **Disabled** | Labeled **"Possible Slapping (bare hands)"** if no weapon linked |
| `kicking` | 0 | **Disabled** | Labeled **"Possible Kicking"** |
| `stabbing` | 0 | **Disabled** | Requires **sharp** weapon linked (`knife` / `scissors` / `axe`) |
| `shooting_pose` | 0 | **Disabled** | Requires **firearm** linked (`handgun` / `long_gun`) |

> All action alerts are prefixed **"Possible ..."** and flagged `is_uncertain=True` for mandatory human review.

## What to Record (Safe Staged Clips Only)
Use **toy/replica objects** and **consenting participants** only. Aim for **at least 15–30 short clips (2–5 s each) per class**, across at least **3–5 different subjects / camera angles** so the test split contains truly unseen people:

1. **`normal` (critical for low false alarms):**
   - Walking, sitting, standing, stretching
   - **Holding & talking on a cell phone** (near chest, waist, and ear)
   - Holding a TV remote, pen, bottle, umbrella, empty raised hand
   - **Waving vigorously**, clapping, handing an object to someone
2. **`punching` (bare hands):**
   - Staged air-punch / shadow-box toward a pad or open space, no weapon in hand
3. **`slapping` (bare hands):**
   - Staged open-hand sweeping motion from shoulder height, no weapon in hand
4. **`kicking`:**
   - Staged front/side kick toward open space or padded target
5. **`stabbing` (replica sharp object):**
   - Staged thrusting motion holding a **rubber/plastic training knife**
6. **`shooting_pose` (replica firearm):**
   - Staged two-hand/one-hand aiming stance holding a **brightly-marked toy/replica handgun or long gun**

## Manifest CSV Format & Training Command
Create `Dataset/actions/manifest.csv`:
```csv
video_path,label,source_group
Dataset/actions/clips/phone_subjA_01.mp4,normal,subjA
Dataset/actions/clips/wave_subjA_01.mp4,normal,subjA
Dataset/actions/clips/punch_subjA_01.mp4,punching,subjA
Dataset/actions/clips/slap_subjB_01.mp4,slapping,subjB
```

Then run (automatically disables any class with fewer than 15 clips and saves real per-class P/R/F1 + confusion matrix to `docs/actions_eval.json`):
```bash
.venv/bin/python ml/train/train_action_classifier.py \
  --manifest Dataset/actions/manifest.csv \
  --min-samples-per-class 15 \
  --epochs 35 \
  --device mps
```
