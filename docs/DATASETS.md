# Datasets Documentation

## 1. Local `Dataset/` Inspection
- `Dataset/VisDrone/`: VisDrone2019-DET (`8,629` images, aerial drone imagery only; reserved for optional per-camera `aerial` mode — `ml/models/visdrone.pt`).
- `Dataset/weapons_raw/`: Downloaded licensed weapon & hard-negative archives (git-ignored).
- `Dataset/weapons_clean/`: Cleaned, deduplicated, verified YOLO dataset (`2,335` images, git-ignored).

## 2. Rejected Dataset (Visual QA Catch!)
- **`Subh775/WeaponDetection` (Hugging Face, `cc-by-4.0`):** **EXCLUDED.** Automated checks found **5,216 out-of-bounds bounding boxes** (`3,167` train, `907` val, `1,142` test; e.g., `xc=2.60, yc=7.25`), and visual inspection of `docs/weapon_samples/` confirmed shifted/corrupted coordinates (boxes drawn on empty white background/floor).

## 3. Accepted Licensed Weapon Sources (`Dataset/weapons_clean/`)
| Source | License | Images Kept | Notes |
|---|---|---:|---|
| `Turki-Alshuaibi/haris-weapon-detection-dataset-curated` (`ds_1`, `ds_3`, `ds_5`, `ds_6`) | **CC BY 4.0** | 1,295 | Real CCTV hallways, hand-held, dark, blurred, and side-view `gun` & `knife` (visual QA passed; minor stock-photo unlabelled duplicate-gun noise noted). `ds_1` grouped strictly by scene. |
| MS COCO `val2017` (positives: `knife`, `scissors`, `baseball bat` → `bat`) | **CC BY 4.0** (annotations) | 299 | Everyday indoor/outdoor multi-angle examples. |
| MS COCO `val2017` (hard negatives: `cell phone`, `remote`, `bottle`, `umbrella`, zero weapons) | **CC BY 4.0** (annotations) | 741 | Empty `.txt` label files to suppress false alarms on phones/remotes/bottles/umbrellas. |

*Global deduplication:* **SHA-256 + 8×8 perceptual `ahash` (Hamming ≤ 3)** dropped **368 near-duplicates** across all splits so duplicates cannot leak into `val` or `test`. `4` invalid label lines dropped.

## 4. Exact Cleaned Counts Per Class (`Dataset/weapons_clean/data.yaml`)
Total: **`2,335` images** (`train=1,622`, `val=358`, `test=355`), including **`1,048` hard-negative background images** (`train=719`, `val=162`, `test=167`).

| Class | Train (imgs / boxes) | Val (imgs / boxes) | Test (imgs / boxes) | Total (imgs / boxes) | Status / Flag |
|---|---:|---:|---:|---:|---|
| `gun` *(handgun + long gun combined)* | 294 / 304 | 67 / 73 | 67 / 68 | **428 / 445** | Strong enough to train; merged firearm label |
| `knife` | 522 / 587 | 112 / 129 | 104 / 134 | **738 / 850** | Strong |
| `bat` | 69 / 103 | 15 / 27 | 11 / 11 | **95 / 141** | **WEAK** (small count; needs more handheld CCTV examples) |
| `scissors` | 19 / 26 | 3 / 4 | 6 / 6 | **28 / 36** | **VERY WEAK** (very few examples) |
| `handgun` vs `long_gun` (separate) | 0 | 0 | 0 | **0** | **NOT TRAINED** (requires Roboflow/manual separated dataset) |
| `stick_rod` | 0 | 0 | 0 | **0** | **NOT TRAINED** (no licensed dataset downloaded) |
| `axe` | 0 | 0 | 0 | **0** | **NOT TRAINED** (no licensed dataset downloaded) |

Hard-negative coverage:
- Included: `cell phone`, `remote`, `bottle`, `umbrella` (COCO `val2017`) + background frames.
- **Still missing / recommended:** `wallet`, `pen`, `tool`, dedicated `empty hand` close-ups (add once `ROBOFLOW_API_KEY` is saved or manual photos are placed in `Dataset/hard_negatives/`).

## 5. Action Model Data Status (`PoseWeaponGRU`)
All 7 action classes (`normal`, `punching`, `slapping`, `kicking`, `pushing`, `stabbing`, `shooting_pose`) have **0 local labelled clips** and are **disabled (`not trained`)**. See [ACTION_DATA_NEEDED.md](file:///Users/kirpalsingh/Desktop/Khushi%20Project/docs/ACTION_DATA_NEEDED.md).

## 6. Pretrained Models Active
| Model | File | Purpose |
|---|---|---|
| YOLO11n | `ml/models/yolo11n.pt` | Person, bag, vehicle detection & tracking (CCTV/webcam mode) |
| YOLO11s *(base for `weapons.pt`)* | `ml/models/yolo11s.pt` | Base weights fine-tuned into `ml/models/weapons.pt` |
| YOLO11n-pose | `ml/models/yolo11n-pose.pt` | 17 COCO body keypoints |
| MediaPipe Hands / Face | `hand_landmarker.task`, `face_landmarker.task` | Hand crops & face visibility (no ID/emotion) |
| VisDrone YOLO11n | `ml/models/visdrone.pt` | Optional per-camera `aerial` mode |
