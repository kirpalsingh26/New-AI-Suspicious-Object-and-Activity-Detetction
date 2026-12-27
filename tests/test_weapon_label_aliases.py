from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.data.prepare_weapons_dataset import canonicalize_class
from app.vision.weapons.detector import WeaponDetector


@pytest.mark.parametrize(
    ("raw", "canonical"),
    [
        ("gun", "handgun"),
        ("pistol", "handgun"),
        ("rifle", "long_gun"),
        ("shotgun", "long_gun"),
        ("bat", "bat"),
        ("baseball bat", "bat"),
        ("club", "bat"),
        ("rod", "stick_rod"),
        ("stick", "stick_rod"),
        ("stick or rod", "stick_rod"),
    ],
)
def test_weapon_training_aliases_map_to_canonical_classes(raw: str, canonical: str):
    assert canonicalize_class(raw) == canonical


@pytest.mark.parametrize(
    ("raw", "canonical"),
    [
        ("gun", "handgun"),
        ("pistol", "handgun"),
        ("rifle", "long_gun"),
        ("shotgun", "long_gun"),
        ("bat", "bat"),
        ("baseball bat", "bat"),
        ("club", "bat"),
        ("rod", "stick_rod"),
        ("stick", "stick_rod"),
        ("stick or rod", "stick_rod"),
    ],
)
def test_runtime_weapon_aliases_match_training_remap(raw: str, canonical: str):
    detector = object.__new__(WeaponDetector)
    assert detector._classify_weapon(raw)[0] == canonical
