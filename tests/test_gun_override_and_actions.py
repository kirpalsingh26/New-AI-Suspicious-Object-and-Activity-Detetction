from __future__ import annotations

import importlib.util
from pathlib import Path

import cv2
import numpy as np
import torch

from app.services.pipeline import suppress_conflicting_coco_detections
from app.vision.actions.recognizer import (
    ACTION_CLASSES,
    FEATURE_DIM,
    ActionRecognizer,
    PoseWeaponGRU,
    extract_pose_weapon_features,
    is_aiming_shooting_pose,
)
from app.vision.types import Detection, PoseResult, TrackState, WeaponCandidate

ROOT = Path(__file__).resolve().parents[1]


def _load_prepare_module():
    spec = importlib.util.spec_from_file_location(
        "prepare_weapons_dataset", ROOT / "ml" / "data" / "prepare_weapons_dataset.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_track(
    track_id: int,
    class_name: str,
    conf: float,
    bbox: tuple[float, float, float, float],
    pose: PoseResult | None = None,
) -> TrackState:
    x1, y1, x2, y2 = bbox
    return TrackState(
        track_id=track_id,
        class_name=class_name,
        bbox=bbox,
        confidence=conf,
        foot_point=((x1 + x2) / 2.0, y2),
        center=((x1 + x2) / 2.0, (y1 + y2) / 2.0),
        height_px=max(1.0, y2 - y1),
        first_seen=0.0,
        last_seen=1.0,
        pose=pose,
    )


def _make_person_with_arm(track_id: int, extended_aim: bool) -> TrackState:
    # 17 COCO keypoints: 5=L_sh, 6=R_sh, 7=L_el, 8=R_el, 9=L_wr, 10=R_wr, 11=L_hip, 12=R_hip
    kps = [(120.0, 120.0, 0.9) for _ in range(17)]
    kps[5] = (120.0, 140.0, 0.95)
    kps[11] = (120.0, 260.0, 0.95)
    kps[6] = (160.0, 140.0, 0.95)
    kps[12] = (160.0, 260.0, 0.95)
    if extended_aim:
        # Right arm extended horizontally at shoulder height
        kps[8] = (210.0, 140.0, 0.95)
        kps[10] = (260.0, 140.0, 0.95)
        # Left arm down
        kps[7] = (115.0, 195.0, 0.95)
        kps[9] = (115.0, 250.0, 0.95)
    else:
        # Both arms hanging down casually (holding gun at rest != shooting!)
        kps[8] = (165.0, 200.0, 0.95)
        kps[10] = (170.0, 255.0, 0.95)
        kps[7] = (115.0, 200.0, 0.95)
        kps[9] = (110.0, 255.0, 0.95)
    return _make_track(
        track_id,
        "person",
        0.95,
        (80.0, 80.0, 200.0, 340.0),
        pose=PoseResult(track_id=track_id, keypoints=kps, torso_angle_deg=5.0),
    )


def _forced_model(target_class: str) -> PoseWeaponGRU:
    model = PoseWeaponGRU(input_dim=FEATURE_DIM, hidden_dim=64, num_classes=len(ACTION_CLASSES))
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.head[-1].bias[ACTION_CLASSES.index(target_class)] = 10.0
    model.eval()
    return model


def test_weapon_overrides_overlapping_cell_phone_and_remote():
    phone_overlap = Detection(class_name="cell phone", class_id=67, confidence=0.51, bbox=(100, 100, 160, 160))
    remote_overlap = Detection(class_name="remote", class_id=65, confidence=0.42, bbox=(102, 102, 158, 158))
    phone_far = Detection(class_name="cell phone", class_id=67, confidence=0.72, bbox=(400, 400, 460, 460))
    person = Detection(class_name="person", class_id=0, confidence=0.90, bbox=(50, 50, 250, 350))

    tr_overlap = _make_track(1, "cell phone", 0.51, (100, 100, 160, 160))
    tr_far = _make_track(2, "cell phone", 0.72, (400, 400, 460, 460))
    tr_person = _make_track(3, "person", 0.90, (50, 50, 250, 350))

    gun = WeaponCandidate(
        class_name="handgun",
        group_type="firearm",
        length_class="short",
        confidence=0.78,
        bbox=(98, 98, 162, 162),
        source_model="custom_hand_crop",
    )

    kept_dets, kept_tracks = suppress_conflicting_coco_detections(
        [phone_overlap, remote_overlap, phone_far, person],
        [tr_overlap, tr_far, tr_person],
        [gun],
        min_weapon_conf=0.45,
        iou_thresh=0.35,
    )
    assert [(d.class_name, d.bbox[0]) for d in kept_dets] == [("cell phone", 400), ("person", 50)]
    assert [t.track_id for t in kept_tracks] == [2, 3]


def test_low_confidence_weapon_does_not_override_cell_phone():
    phone = Detection(class_name="cell phone", class_id=67, confidence=0.60, bbox=(100, 100, 160, 160))
    tr_phone = _make_track(1, "cell phone", 0.60, (100, 100, 160, 160))
    weak_gun = WeaponCandidate(
        class_name="handgun",
        group_type="firearm",
        length_class="short",
        confidence=0.30,
        bbox=(100, 100, 160, 160),
        source_model="custom_hand_crop",
    )
    kept_dets, kept_tracks = suppress_conflicting_coco_detections(
        [phone], [tr_phone], [weak_gun], min_weapon_conf=0.45, iou_thresh=0.35
    )
    assert len(kept_dets) == 1
    assert len(kept_tracks) == 1


def test_prepare_weapons_dataset_7_classes_dedup_and_source_split(tmp_path: Path):
    prep = _load_prepare_module()
    raw = tmp_path / "raw"
    (raw / "images").mkdir(parents=True)
    (raw / "labels").mkdir(parents=True)
    (raw / "data.yaml").write_text("names: [pistol, rifle, phone, stick]\n", encoding="utf-8")

    def _write_img(path: Path, seed: int):
        rng = np.random.default_rng(seed)
        cv2.imwrite(str(path), rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8))

    _write_img(raw / "images" / "camA_01.png", 1)
    (raw / "labels" / "camA_01.txt").write_text(
        "0 0.5 0.5 0.4 0.4\n"
        "2 0.5 0.5 0.3 0.3\n"
        "1 1.5 0.5 0.3 0.3\n"
        "3 0.5 0.5 0.005 0.005\n"
        "bad line here\n",
        encoding="utf-8",
    )
    cv2.imwrite(str(raw / "images" / "camA_02.png"), cv2.imread(str(raw / "images" / "camA_01.png")))
    (raw / "labels" / "camA_02.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")

    _write_img(raw / "images" / "camB_01.png", 2)
    (raw / "labels" / "camB_01.txt").write_text("1 0.5 0.5 0.5 0.2\n", encoding="utf-8")

    _write_img(raw / "images" / "camC_01.png", 3)
    (raw / "labels" / "camC_01.txt").write_text("3 0.4 0.4 0.2 0.2\n", encoding="utf-8")  # stick -> stick_rod (5)

    hn = tmp_path / "hard_neg"
    hn.mkdir()
    _write_img(hn / "wallet_neg_01.png", 4)

    out = tmp_path / "clean"
    summary = prep.prepare_dataset([raw], [hn], out)

    assert summary["target_classes"] == ["handgun", "long_gun", "knife", "scissors", "bat", "stick_rod", "axe"]
    assert summary["total_kept_images"] == 4
    assert summary["dropped"]["duplicate_exact"] == 1
    assert summary["dropped"]["unmapped_class"] == 1
    assert summary["dropped"]["out_of_range"] == 1
    assert summary["dropped"]["tiny_box"] == 1
    assert summary["dropped"]["malformed_line"] == 1
    empty_lbls = [p for p in out.rglob("*.txt") if p.read_text(encoding="utf-8").strip() == ""]
    assert len(empty_lbls) == 1
    assert summary["split_class_boxes"]
    assert sum(d.get("stick_rod", 0) for d in summary["split_class_boxes"].values()) == 1


def test_action_recognizer_7_classes_2person_and_held_gun_not_shooting():
    rec = ActionRecognizer()
    assert rec.classes == ["normal", "punching", "slapping", "kicking", "pushing", "stabbing", "shooting_pose"]
    assert "not trained" in rec.health().details.lower()

    # Forward shape check with 74-dim 2-person features
    dummy = torch.zeros((2, 16, FEATURE_DIM), dtype=torch.float32)
    assert PoseWeaponGRU()(dummy).shape == (2, 7)

    p_rest = _make_person_with_arm(1, extended_aim=False)
    p_aim = _make_person_with_arm(1, extended_aim=True)
    p_other = _make_person_with_arm(2, extended_aim=False)
    assert not is_aiming_shooting_pose(p_rest)
    assert is_aiming_shooting_pose(p_aim)

    feats_2p = extract_pose_weapon_features(p_rest, [], all_tracks=[p_rest, p_other])
    assert len(feats_2p) == FEATURE_DIM
    assert feats_2p[68] == 1.0  # second person present flag

    # Held gun down at rest MUST NOT trigger shooting_pose
    rec.seq_len = 4
    rec.threshold = 0.65
    rec._buffers.clear()
    rec._model = _forced_model("shooting_pose")
    rec.enabled_classes = {"shooting_pose"}
    gun = WeaponCandidate(
        class_name="handgun", group_type="firearm", length_class="short",
        confidence=0.85, bbox=(120, 220, 160, 260), linked_track_id=1,
    )
    events = []
    for i in range(4):
        events = rec.evaluate(1, [p_rest, p_other], float(i), weapons=[gun])
    assert events == []

    # Extended aiming pose WITH linked firearm fires Possible Shooting Pose (critical)
    rec._buffers.clear()
    for i in range(4):
        events = rec.evaluate(1, [p_aim, p_other], float(i), weapons=[gun])
    assert len(events) == 1
    assert events[0]["label"] == "Possible Shooting Pose"
    assert events[0]["severity"] == "critical"

    # Bare-hands punching (single person, no weapon)
    rec._buffers.clear()
    rec._model = _forced_model("punching")
    rec.enabled_classes = {"punching"}
    for i in range(4):
        events = rec.evaluate(1, [p_rest], float(i), weapons=[])
    assert len(events) == 1
    assert events[0]["label"] == "Possible Punching (bare hands)"
    assert events[0]["explanation"]["bare_hands"] is True

    # Disabled class must not fire
    rec._buffers.clear()
    rec.enabled_classes = set()
    for i in range(4):
        events = rec.evaluate(1, [p_rest], float(i), weapons=[])
    assert events == []
