"""Train Random Forest sensor-fusion classifier once real labelled readings exist.

Input CSV columns:
  video_confidence, pir_motion_hits, min_ultrasonic_cm, total_readings, label (0=false, 1=real_event)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", default="ml/models/sensor_fusion_rf.joblib")
    args = parser.parse_args()

    arr = np.loadtxt(args.csv, delimiter=",", skiprows=1, dtype=np.float32)
    X, y = arr[:, :4], arr[:, 4].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=150, random_state=42, class_weight="balanced")
    clf.fit(X_tr, y_tr)
    print(classification_report(y_te, clf.predict(X_te), zero_division=0))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, out)
    print(f"Saved Random Forest sensor fusion model to {out}")


if __name__ == "__main__":
    main()
