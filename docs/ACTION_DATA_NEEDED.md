# Action Model Training Data Needed (`PoseWeaponGRU` — 7 Classes)

The action classifier (`backend/app/vision/actions/recognizer.py`) is **separate from the weapon object detector** (`ml/models/weapons.pt`). It runs on **16-frame temporal sequences** of **1- or 2-person normalized pose keypoints** plus linked weapon flags (`firearm`, `sharp`, `blunt`).

## Why RWF-2000 Cannot Train These Classes
RWF-2000 only provides **binary** clip labels (`Fight` vs `NonFight`). It does not label which specific action happened inside a clip (`punching`, `slapping`, `kicking`, `pushing`, `stabbing`, `shooting_pose`) nor verify whether a weapon was present (`bare hands` vs armed).

## Current Status of All 7 Classes
All 7 classes currently have **0 local labelled clips** and are therefore **explicitly disabled** and reported as **`not trained`** (`enabled_classes: []` in `config/settings.yaml`; `ml/models/action_model.pt` does not exist):

| Class | Local Clips | Status | Rule / Guardrail |
|---|---|---|---|
| `normal` | 0 | **not trained** | Negatives: phone use, waving, handshakes, walking, holding a gun at rest |
| `punching` | 0 | **not trained** | Shown as **"Possible Punching (bare hands)"** when no weapon linked |
| `slapping` | 0 | **not trained** | Shown as **"Possible Slapping (bare hands)"** when no weapon linked |
| `kicking` | 0 | **not trained** | Shown as **"Possible Kicking"** |
| `pushing` | 0 | **not trained** | 2-person pose sequence encouraged; shown as **"Possible Pushing"** |
| `stabbing` | 0 | **not trained** | Requires **sharp** weapon linked (`knife`, `scissors`, `axe`) |
| `shooting_pose` | 0 | **not trained** | Requires **firearm** linked **AND** extended aiming arm near shoulder height (**a held gun is NOT `"shooting"`**) |

> Every action event is prefixed **"Possible ..."** with `is_uncertain=True` for mandatory human review.

## Safe Recording Checklist (Toy Props, No Contact, Consent)
Record **15–30 short clips (2–5 s each) per class** across **3–5 consenting participants / camera angles** so the test split contains unseen people. **No physical contact.** Use clearly marked **toy/replica props** only.

1. **`normal` (critical for reducing false alarms):**
   - Holding & talking on a **cell phone** (chest, ear, waist)
   - **Waving**, **handshakes**, walking, sitting, standing, pointing
   - Holding a remote, wallet, pen, bottle, umbrella, empty raised hand
   - **Holding a toy gun down at rest / side** (to reinforce: held gun ≠ shooting!)
2. **`punching` (bare hands, no contact):** Shadow-punch toward open air or a padded target.
3. **`slapping` (bare hands, no contact):** Open-hand sweeping gesture stopped well short of the other person.
4. **`kicking` (no contact):** Front/side kick in open space or toward a padded target.
5. **`pushing` (2 people, no contact):** Two consenting actors mime pushing motions ~1 m apart with arms extended forward.
6. **`stabbing` (toy rubber knife, no contact):** Staged thrusting motion in open air holding a plastic/rubber prop knife.
7. **`shooting_pose` (brightly marked toy gun):** Staged aiming stance with arm extended near shoulder height holding a toy handgun/long gun.

## Manifest CSV & Training Command
Create `Dataset/actions/manifest.csv`:
```csv
video_path,label,source_group
Dataset/actions/clips/phone_subjA_01.mp4,normal,subjA
Dataset/actions/clips/handshake_subjAB_01.mp4,normal,subjAB
Dataset/actions/clips/punch_subjA_01.mp4,punching,subjA
Dataset/actions/clips/push_subjAB_01.mp4,pushing,subjAB
```

Then run (automatically disables classes below `--min-samples-per-class` and writes real per-class P/R/F1 + confusion matrix to `docs/actions_eval.json`):
```bash
.venv/bin/python ml/train/train_action_classifier.py \
  --manifest Dataset/actions/manifest.csv \
  --min-samples-per-class 15 \
  --epochs 35 \
  --device mps
```
