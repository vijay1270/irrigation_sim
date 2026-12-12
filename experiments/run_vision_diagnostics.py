"""
experiments/run_vision_diagnostics.py

Generates detailed calibration diagnostics, per-source-group confusion
breakdown, overconfidence-safe constrained temperature scaling (T >= 1.0),
and zero-shot out-of-distribution (OOD) validation on 513 unseen PlantVillage
Corn Gray Leaf Spot (Cercospora zeae-maydis) images.

Outputs:
  outputs/vision_calibration_breakdown.csv
  outputs/vision_group_breakdown.csv
  outputs/vision_ood_gls.json
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from vision.calibration import (
    apply_temperature,
    collect_logits,
    fit_temperature,
    per_class_calibration_metrics,
)
from vision.dataset import CLASSES, load_manifest_as_arrays
from vision.model import WaterStressCNN
from vision.train import brier_score_multiclass, expected_calibration_error

OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)


def main():
    manifest = BASE_DIR / "data" / "processed" / "manifest.csv"
    X, y, df = load_manifest_as_arrays(manifest, img_size=96, base_dir=BASE_DIR)

    ckpt = torch.load(OUT_DIR / "model_seed0.pt", map_location="cpu", weights_only=False)
    model = WaterStressCNN(num_classes=len(CLASSES))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    val_idx = np.flatnonzero(df["split"].eq("val"))
    test_idx = np.flatnonzero(df["split"].eq("test"))

    val_logits = collect_logits(model, X[val_idx])
    test_logits = collect_logits(model, X[test_idx])
    yv = y[val_idx]
    yt = y[test_idx]

    t_unconstrained = fit_temperature(val_logits, yv, min_temp=0.05)
    t_safe = fit_temperature(val_logits, yv, min_temp=1.0)

    cal_rows = []
    for split_name, logits, y_sp in [("val", val_logits, yv), ("test", test_logits, yt)]:
        for cal_mode, temp in [
            ("raw (T=1.0)", 1.0),
            (f"unconstrained_val (T={t_unconstrained:.3f})", t_unconstrained),
            (f"safe_constrained (T={t_safe:.3f})", t_safe),
        ]:
            probs = apply_temperature(logits, temp)
            pred = probs.argmax(1)
            acc = float((pred == y_sp).mean())
            mean_conf = float(probs.max(1).mean())
            ece = expected_calibration_error(y_sp, probs)
            brier = brier_score_multiclass(y_sp, probs, len(CLASSES))
            pc = per_class_calibration_metrics(y_sp, probs, CLASSES)
            cal_rows.append({
                "split": split_name,
                "mode": cal_mode,
                "temperature": float(temp),
                "accuracy": acc,
                "mean_confidence": mean_conf,
                "ece": ece,
                "brier": brier,
                "nll": pc["nll"],
                "ece_healthy": pc["class_ece"]["healthy"],
                "ece_water_stressed": pc["class_ece"]["water_stressed"],
                "ece_other_stress": pc["class_ece"]["other_stress"],
            })

    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(OUT_DIR / "vision_calibration_breakdown.csv", index=False)
    print("\n=== VISION CALIBRATION BREAKDOWN (SEED-0) ===")
    print(cal_df.to_string(index=False))

    # Per-group test accuracy breakdown (explains 50% healthy error rate)
    probs_raw_test = apply_temperature(test_logits, 1.0)
    pred_test = probs_raw_test.argmax(1)
    test_df = df.iloc[test_idx].copy()
    test_df["pred_class"] = [CLASSES[p] for p in pred_test]
    test_df["correct"] = (pred_test == yt)
    grp_rows = []
    for (gid, true_cls), g in test_df.groupby(["group_id", "class"]):
        counts = g["pred_class"].value_counts().to_dict()
        grp_rows.append({
            "group_id": gid,
            "true_class": true_cls,
            "n": int(len(g)),
            "correct": int(g["correct"].sum()),
            "accuracy": float(g["correct"].mean()),
            "pred_healthy": int(counts.get("healthy", 0)),
            "pred_water_stressed": int(counts.get("water_stressed", 0)),
            "pred_other_stress": int(counts.get("other_stress", 0)),
        })
    grp_df = pd.DataFrame(grp_rows)
    grp_df.to_csv(OUT_DIR / "vision_group_breakdown.csv", index=False)
    print("\n=== PER-SOURCE TEST BREAKDOWN (SEED-0) ===")
    print(grp_df.to_string(index=False))

    # Independent OOD evaluation: unseen PlantVillage Gray Leaf Spot (513 images)
    gls_dir = (
        BASE_DIR
        / "data"
        / "raw"
        / "plantvillage"
        / "Plant_leave_diseases_dataset_without_augmentation"
        / "Corn___Cercospora_leaf_spot Gray_leaf_spot"
    )
    gls_files = sorted(glob.glob(str(gls_dir / "*.jpg")))
    if gls_files:
        X_gls = np.array(
            [np.asarray(Image.open(p).convert("RGB").resize((96, 96)), dtype=np.uint8) for p in gls_files]
        )
        gls_logits = collect_logits(model, X_gls)
        gls_probs = apply_temperature(gls_logits, t_safe)
        gls_preds = gls_probs.argmax(1)
        ood_summary = {
            "dataset": "PlantVillage Corn___Cercospora_leaf_spot Gray_leaf_spot (unseen class)",
            "n_images": int(len(gls_files)),
            "pred_healthy": int((gls_preds == 0).sum()),
            "pred_water_stressed": int((gls_preds == 1).sum()),
            "pred_other_stress": int((gls_preds == 2).sum()),
            "biotic_recall_pct": float((gls_preds == 2).mean() * 100.0),
            "water_stress_false_positive_pct": float((gls_preds == 1).mean() * 100.0),
        }
        with open(OUT_DIR / "vision_ood_gls.json", "w") as f:
            json.dump(ood_summary, f, indent=2)
        print("\n=== OOD UNSEEN GRAY LEAF SPOT VALIDATION ===")
        print(json.dumps(ood_summary, indent=2))


if __name__ == "__main__":
    main()
