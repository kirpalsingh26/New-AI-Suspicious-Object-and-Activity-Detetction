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
