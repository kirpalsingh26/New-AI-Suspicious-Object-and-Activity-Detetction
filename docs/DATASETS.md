# Datasets Documentation

## 1. Roboflow + COCO Master Weapon Dataset (`Dataset/weapons_rf_clean/`) — Ready for Training
Built with [download_roboflow_datasets.py](file:///Users/kirpalsingh/Desktop/Khushi%20Project/ml/data/download_roboflow_datasets.py) and [build_roboflow_master_dataset.py](file:///Users/kirpalsingh/Desktop/Khushi%20Project/ml/data/build_roboflow_master_dataset.py) (**all sources verified `CC BY 4.0`**).

### Sources & Licenses
| Source | License | Raw Files | Kept Unique Images | Mapped Classes |
|---|---|---:|---:|---|
| `weapon-detect-qbsiw/yolo-weapon-detection` (v9) | **CC BY 4.0** | 10,833 | **2,102** | `handgun` (861), `long_gun` (882), `knife` (381) |
| `weopon-detection/weapon-detection-using-yolov8` (v1) | **CC BY 4.0** | 671 | **420** | `handgun` (89), `long_gun` (145), `knife` (186) |
| `yolo-otbw9/weapon-detection-o4mdd` (v11) | **CC BY 4.0** | 7,493 | **1,581** | `handgun` (440), `long_gun` (755), `knife` (219), `axe` (170) |
| `dataset-pizme/baseball-bat` (v1) | **CC BY 4.0** | 1,128 | **1,040** | `bat` (1,040) |
| MS COCO `val2017` (positives) | **CC BY 4.0** *(annotations)* | 304 | **292** | `knife` (177), `bat` (89), `scissors` (28) |
| MS COCO `val2017` (hard negatives: `cell phone`, `remote`, `bottle`, `umbrella`) | **CC BY 4.0** *(annotations)* | 747 | **733** | empty `.txt` background images |

### Deduplication & Quality Filtering
- Removed **`7,234`** Roboflow augmentation siblings (same base stem before `.rf.<hash>`).
- Removed **`3,428`** perceptual near-duplicates (8×8 `ahash`, Hamming ≤ 3) across ALL sources so no augmented/near-dup leaks between `train`/`val`/`test`.
- Removed **`15`** exact SHA-256 duplicates, **`14`** invalid-only labels, **`2,385`** unmapped-only labels (`person`/`Gunmen`/`Tank`/`Missile`/`rpg`), and **`1,932`** empty non-hard-negative exports.
- Visual QA passed on [grid_all_classes.jpg](file:///Users/kirpalsingh/Desktop/Khushi%20Project/docs/weapon_samples_v2/grid_all_classes.jpg) — tight bounding boxes on every class.

### Exact Cleaned Counts Per Class (`6,168` total = `4,270` train / `948` val / `950` test)
| Class | Train (imgs / boxes) | Val (imgs / boxes) | Test (imgs / boxes) | Total (imgs / boxes) | Notes / Flags |
|---|---:|---:|---:|---:|---|
| `handgun` | 948 / 1,146 | 230 / 274 | 212 / 234 | **1,390 / 1,654** | Strong (4.7× larger than previous merged `gun` run) |
| `long_gun` | 1,230 / 1,448 | 282 / 338 | 270 / 356 | **1,782 / 2,142** | Strong, cleanly separated from `handgun` |
| `bat` | 811 / 924 | 158 / 189 | 160 / 187 | **1,129 / 1,300** | Strong (mostly sports/hand-held bats) |
| `knife` | 665 / 834 | 140 / 178 | 158 / 203 | **963 / 1,215** | Strong (includes indoor CCTV hallway hand-held knives) |
| `axe` | 117 / 133 | 19 / 20 | 34 / 38 | **170 / 191** | **Weak / domain gap** (many `battleaxe` images are decorative/fantasy, not utility axes) |
| `scissors` | 18 / 25 | 2 / 3 | 8 / 8 | **28 / 36** | **Very weak** (needs a dedicated CC BY 4.0 scissors dataset) |
| `stick_rod` | 0 | 0 | 0 | **0** | **Not included** (no clean CC BY 4.0 stick/rod dataset found) |
| Hard negatives *(COCO empty labels)* | 504 | 119 | 110 | **733** | Covers `cell phone`, `remote`, `bottle`, `umbrella`; **`wallet`, `pen`, `tool`, `empty hand`** still recommended |

## 2. Rejected Dataset
- **`Subh775/WeaponDetection` (Hugging Face):** Excluded — visual QA caught shifted/corrupted boxes and `5,216` out-of-bounds coordinates.

## 3. Earlier 4-Class Baseline (`Dataset/weapons_clean/`, `2,335` imgs)
Used for the initial 25-epoch baseline (`ml/models/weapons.pt`, `docs/weapons_eval.json`, `gun mAP@50 = 0.4955`). Replaced by `Dataset/weapons_rf_clean/` for the upcoming retrain.

## 4. Action Data (`PoseWeaponGRU`)
All 7 action classes (`normal`, `punching`, `slapping`, `kicking`, `pushing`, `stabbing`, `shooting_pose`) currently have **0 local labelled clips** and are **disabled (`not trained`)**. See [ACTION_DATA_NEEDED.md](file:///Users/kirpalsingh/Desktop/Khushi%20Project/docs/ACTION_DATA_NEEDED.md).

## 5. Canonical Weapon Retraining Set
`Dataset/weapons_retrain_clean/` is generated from the existing clean Roboflow/COCO set, the **training split only** of `Dataset/weapons_raw/haris_curated/`, and COCO hard negatives. The Haris source contributes additional person-held gun/knife examples; exact and perceptual duplicates are removed before the preserved test split is evaluated.

All labels are remapped to the runtime seven-class taxonomy:
`handgun`, `long_gun`, `knife`, `scissors`, `bat`, `stick_rod`, `axe`.
Aliases include `gun`/`pistol` → `handgun`, `rifle`/`shotgun` → `long_gun`,
`baseball bat`/`club` → `bat`, and `stick`/`rod`/`stick or rod` → `stick_rod`.
Generic `gun` labels do not distinguish handgun from long gun, so are mapped to
`handgun`. Current train split box counts are `handgun` 1,465, `long_gun`
1,396, `knife` 1,162, `scissors` 24, `bat` 880, `axe` 128, and `stick_rod` 0.
The Haris curated train-only source adds hand-held gun/knife examples; the
`stick_rod` class has no labeled examples and must be treated as untrained.

Rebuild the retraining data (use a different `--out` if the destination already
contains data):

```bash
.venv/bin/python ml/data/prepare_weapons_dataset.py \
  --sources Dataset/weapons_rf_clean Dataset/weapons_raw/haris_curated \
  --hard-negatives Dataset/weapons_raw/hard_neg_coco \
  --out Dataset/weapons_retrain_clean
```

Train and evaluate the canonical detector:

```bash
PYTHONPATH=backend .venv/bin/python ml/train/train_weapons_yolo.py \
  --data Dataset/weapons_retrain_clean/data.yaml \
  --base ml/models/yolo11s.pt --epochs 40 --imgsz 640 --batch 32 --device mps \
  --name weapons_reconciled_yolo11s \
  --out ml/models/weapons_retrained.pt \
  --report docs/weapons_retrained_eval.json
```

Compare the old and retrained models on the untouched test split and an uploaded
video. The JSON includes the held-out confusion matrices and class metrics, plus
per-frame raw video boxes, classes, confidence scores, detection source (full
frame or hand crop), and object-level vote results. The video has no ground-truth
labels, so its counts are diagnostics rather than accuracy measurements.

```bash
PYTHONPATH=backend:. .venv/bin/python ml/evaluate/evaluate_weapon_reconciliation.py \
  --before-model ml/models/weapons.pt \
  --after-model ml/models/weapons_retrained.pt \
  --data Dataset/weapons_retrain_clean/data.yaml \
  --video /path/to/your-video.mp4 \
  --before-thresholds docs/weapons_eval.json \
  --after-thresholds docs/weapons_retrained_eval.json \
  --out docs/weapon_reconciliation_eval.json
```
