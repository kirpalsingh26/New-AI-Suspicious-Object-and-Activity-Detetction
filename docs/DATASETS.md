# Datasets Documentation

## 1. Local `Dataset/` Inspection Result
The workspace `Dataset/` folder currently contains **240 files** from the VisDrone repositories:
- `VisDrone-Dataset-master`
- `VisDrone2018-DET-toolkit-master`
- `VisDrone2018-MOT-toolkit-master`
- `VisDrone2018-SOT-toolkit-master`
- `VisDrone2018-VID-toolkit-master`

File breakdown: 195 `.m` MATLAB scripts, 7 `.md` READMEs, 6 `.txt`, compiled MEX binaries, C/C++ helpers, and 2 ROC plot PNGs. **Zero surveillance images or video frames are present.** Because VisDrone is aerial drone imagery, it is reserved strictly for an optional aerial mode, not main CCTV training.

## 2. Pretrained Models Currently Active (No Manual Download Needed)
| Model | File | Purpose | License / Source |
|---|---|---|---|
| YOLO11n | `ml/models/yolo11n.pt` | Person, bags, vehicles, plus COCO proxy for `knife`, `scissors`, `baseball bat` | Ultralytics AGPL-3.0 |
| YOLO11n-pose | `ml/models/yolo11n-pose.pt` | 17 COCO body keypoints for torso angle / fall / pose | Ultralytics AGPL-3.0 |
| MediaPipe Hand Landmarker | `ml/models/hand_landmarker.task` | 21 3D hand keypoints on cropped person regions | Apache-2.0 (Google AI Edge) |
| MediaPipe Face Landmarker | `ml/models/face_landmarker.task` | Face visibility, coarse head direction, occlusion check (no ID/emotion) | Apache-2.0 (Google AI Edge) |

## 3. Recommended External Datasets for Custom Training
| Task | Dataset | License | Split Discipline | Status |
|---|---|---|---|---|
| Weapons (7 classes + hard negatives: phone, pen, umbrella, bottle, tool, toy) | Curated YOLO datasets on Roboflow Universe (verify individual dataset license & duplicates before use) | Check per dataset | Group all frames from the same source video in one split (train/val/test) | Manual download needed (`TODO_FOR_ME.md`) |
| Violence / Fighting | RWF-2000, UCF-Crime | Academic / research only | Split by video file, never random frame split | Manual download needed (`TODO_FOR_ME.md`) |
| Abandoned Objects | ABODA, PETS 2006 | Academic / research | Split by sequence | Manual download needed (`TODO_FOR_ME.md`) |
| Activities | UCF101 + your own consenting staged clips | Academic / user-recorded | Split by clip | Manual recording / download (`TODO_FOR_ME.md`) |

> **Important:** No synthetic or invented accuracy figures are recorded here. Per-class precision, recall, F1, and mAP are computed only when `ml/evaluate/evaluate_system.py` is run against a real held-out labeled dataset.
