"""Image classification experiment.

Default behaviour uses the user's real, locally supplied dataset. There is no
implicit synthetic fallback. Use --allow-synthetic only for pipeline testing.

Outputs:
  manifest.csv (source metadata and fixed image split)
  training_history_seed*.csv
  vision_multiseed_metrics.csv
  vision_summary.json
  model_seed0.pt
  calibration.json
  fig4_training_curves.png
  fig5_confusion_matrix.png
  table_confusion.csv
  table4_inference_performance.csv
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vision.dataset import (CLASSES, build_manifest, load_manifest_as_arrays,
                            make_leakage_safe_split, check_leakage)
from vision.model import WaterStressCNN
from vision.train import train_model, evaluate, plot_training_curves, evaluate_and_report
from vision.calibration import collect_logits, fit_temperature, apply_temperature
from vision.quantize import quantize_model, quantize_static_fx, model_size_kb, estimate_macs, benchmark_cpu

BASE_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)


def generate_synthetic_test_dataset(base_dir: Path, n_per_class=120, seed=123, max_per_class=None):
    """Explicit test-only helper. Never called unless --allow-synthetic."""
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(seed)
    root = base_dir / "data" / "processed"
    for cls in CLASSES:
        (root / cls).mkdir(parents=True, exist_ok=True)
    for cls_i, cls in enumerate(CLASSES):
        for i in range(n_per_class):
            arr = np.zeros((96, 96, 3), dtype=np.uint8)
            base = np.array([70, 135, 50]) if cls_i == 0 else np.array([100, 120, 55]) if cls_i == 1 else np.array([95, 112, 48])
            arr[:] = np.clip(base + rng.normal(0, 10, size=3), 0, 255)
            img = Image.fromarray(arr)
            d = ImageDraw.Draw(img, "RGBA")
            for _ in range(cls_i * 2 + (1 if cls_i else 0)):
                x, y = rng.integers(5, 91, size=2); r = int(rng.integers(4, 14))
                d.ellipse((x-r, y-r, x+r, y+r), fill=(120, 80, 40, 100))
            img.save(root / cls / f"{cls}_synthetic_{i:04d}.png")
    return build_manifest(base_dir, seed=seed, max_per_class=max_per_class)


def _split_arrays(df, X, y):
    train_idx = np.flatnonzero(df["split"].eq("train"))
    val_idx = np.flatnonzero(df["split"].eq("val"))
    test_idx = np.flatnonzero(df["split"].eq("test"))
    return (X[train_idx], y[train_idx], X[val_idx], y[val_idx], X[test_idx], y[test_idx])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4", help="comma-separated training seeds")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-per-class", type=int, default=None)
    ap.add_argument("--allow-synthetic", action="store_true", help="ONLY for local pipeline testing")
    args = ap.parse_args(argv)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    manifest = BASE_DIR / "data" / "processed" / "manifest.csv"
    try:
        manifest = build_manifest(BASE_DIR, out_path=manifest, max_per_class=args.max_per_class, seed=0)
    except Exception as exc:
        if not args.allow_synthetic:
            raise
        print("[WARNING] Real dataset unavailable; creating explicit synthetic TEST DATA ONLY.")
        manifest = generate_synthetic_test_dataset(BASE_DIR, max_per_class=args.max_per_class)

    df = make_leakage_safe_split(manifest, base_dir=BASE_DIR, seed=0, save=True)
    diagnostics = check_leakage(df)
    # When groups.csv provides pre-assigned source-level splits (e.g. temporal splits of a
    # single-plant timelapse), cross_split_group_leak > 0 is EXPECTED and VALID: each
    # source group is partitioned temporally across train/val/test.
    # The critical check is cross_split_hash_leak: identical images in both train and test.
    groups_csv = BASE_DIR / "data" / "processed" / "groups.csv"
    using_preassigned_splits = groups_csv.exists() and "split" in __import__("pandas").read_csv(groups_csv).columns
    if diagnostics["cross_split_hash_leak"]:
        raise RuntimeError(f"CRITICAL: Exact-duplicate hash leakage across splits: {diagnostics}")
    if diagnostics["cross_split_group_leak"] and not using_preassigned_splits:
        raise RuntimeError(f"Dataset group leakage detected: {diagnostics}")
    if diagnostics["cross_split_group_leak"] and using_preassigned_splits:
        print(f"[INFO] cross_split_group_leak={diagnostics['cross_split_group_leak']} is expected: "
              f"all groups recur across partitions. Source generalization is untested.")
    print("Leakage diagnostics:", diagnostics)
    print(df.groupby(["class", "split"]).size().unstack(fill_value=0))


    X, y, df = load_manifest_as_arrays(manifest, img_size=96, base_dir=BASE_DIR)
    Xtr, ytr, Xv, yv, Xt, yt = _split_arrays(df, X, y)

    model_template = WaterStressCNN()
    n_params = model_template.count_params()
    macs = estimate_macs(model_template)
    assert 40000 < n_params < 44000, n_params
    print(f"CNN params={n_params:,}; MACs={macs:,}")

    metrics = []
    seed0_model = None
    seed0_history = None
    seed0_res = None
    seed0_temp = 1.0

    for seed in seeds:
        model, history = train_model(Xtr, ytr, Xv, yv, epochs=args.epochs,
                                      batch_size=args.batch_size, patience=10, seed=seed)
        history.to_csv(OUT_DIR / f"training_history_seed{seed}.csv", index=False)
        if seed == seeds[0]:
            seed0_model, seed0_history = model, history
            plot_training_curves(history, out_dir=OUT_DIR)

        res = evaluate(model, Xt, yt)
        # Temperature scaling is fit only on the validation set.
        val_logits = collect_logits(model, Xv)
        temperature = fit_temperature(val_logits, yv)
        test_logits = collect_logits(model, Xt)
        cal_probs = apply_temperature(test_logits, temperature)
        cal_pred = cal_probs.argmax(1)
        from vision.train import expected_calibration_error, brier_score_multiclass
        cal_acc = float((cal_pred == yt).mean())
        cal_ece = expected_calibration_error(yt, cal_probs)
        cal_brier = brier_score_multiclass(yt, cal_probs, len(CLASSES))
        metrics.append({"seed": seed, "accuracy": res["accuracy"],
                        "precision_macro": res["precision_macro"], "recall_macro": res["recall_macro"],
                        "f1_macro": res["f1_macro"], "ece_raw": res["ece"], "brier_raw": res["brier"],
                        "temperature": temperature, "accuracy_calibrated": cal_acc,
                        "ece_calibrated": cal_ece, "brier_calibrated": cal_brier,
                        "best_epoch": int(history.loc[history["val_loss"].idxmin(), "epoch"])})

        if seed == seeds[0]:
            seed0_res = res
            seed0_temp = temperature
            torch.save({"state_dict": model.cpu().state_dict(), "temperature": temperature,
                        "classes": CLASSES, "img_size": 96, "n_params": n_params},
                       OUT_DIR / "model_seed0.pt")

    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(OUT_DIR / "vision_multiseed_metrics.csv", index=False)
    agg = {}
    for col in ["accuracy", "precision_macro", "recall_macro", "f1_macro", "ece_raw", "brier_raw",
                "accuracy_calibrated", "ece_calibrated", "brier_calibrated"]:
        agg[f"{col}_mean"] = float(metrics_df[col].mean())
        agg[f"{col}_std"] = float(metrics_df[col].std(ddof=1)) if len(metrics_df) > 1 else 0.0

    # Seed-0 detailed confusion matrix remains useful for figures; the paper
    # should cite the multi-seed aggregate as the primary performance result.
    evaluate_and_report(seed0_model.cpu(), Xt, yt, out_dir=OUT_DIR)

    qmodel = quantize_model(seed0_model.cpu())
    static_qmodel = quantize_static_fx(seed0_model.cpu(), Xtr, max_samples=min(256, len(Xtr)))
    cpu_fp32 = benchmark_cpu(seed0_model.cpu(), repeats=50, warmup=10)
    cpu_q = benchmark_cpu(qmodel.cpu(), repeats=50, warmup=10)
    cpu_static = benchmark_cpu(static_qmodel.cpu(), repeats=50, warmup=10)
    dynamic_logits = []
    static_logits = []
    static_inputs = torch.tensor(Xt, dtype=torch.float32).permute(0,3,1,2) / 255.0
    with torch.no_grad():
        for start in range(0, len(static_inputs), 64):
            dynamic_logits.append(qmodel(static_inputs[start:start+64]))
            static_logits.append(static_qmodel(static_inputs[start:start+64]))
    dynamic_pred = torch.cat(dynamic_logits).argmax(1).numpy()
    dynamic_acc = float((dynamic_pred == yt).mean())
    static_pred = torch.cat(static_logits).argmax(1).numpy()
    static_acc = float((static_pred == yt).mean())
    table4 = pd.DataFrame([
        {"platform": "Reference CPU", "model": "FP32", "size_kb": round(model_size_kb(seed0_model), 1),
         "mean_ms": round(cpu_fp32["mean_ms"], 3), "median_ms": round(cpu_fp32["median_ms"], 3),
         "p95_ms": round(cpu_fp32["p95_ms"], 3), "macs": macs,
         "test_accuracy": round(seed0_res["accuracy"], 5), "quantization": "none"},
        {"platform": "Reference CPU", "model": "Dynamic INT8 (Linear only)", "size_kb": round(model_size_kb(qmodel), 1),
         "mean_ms": round(cpu_q["mean_ms"], 3), "median_ms": round(cpu_q["median_ms"], 3),
         "p95_ms": round(cpu_q["p95_ms"], 3), "macs": macs, "test_accuracy": round(dynamic_acc, 5),
         "quantization": "Linear weights INT8; Conv2d not quantized"},
        {"platform": "Reference CPU", "model": "Static INT8 FX (Conv + Linear)", "size_kb": round(model_size_kb(static_qmodel), 1),
         "mean_ms": round(cpu_static["mean_ms"], 3), "median_ms": round(cpu_static["median_ms"], 3),
         "p95_ms": round(cpu_static["p95_ms"], 3), "macs": macs, "test_accuracy": round(static_acc, 5),
         "quantization": "Post-training static INT8; CPU reference"},
    ])
    torch.save(static_qmodel, OUT_DIR / "model_seed0_static_int8_cpu.pt")
    table4.to_csv(OUT_DIR / "table4_inference_performance.csv", index=False)

    # Calibration metadata for downstream multimodal fusion evaluation.
    with open(OUT_DIR / "calibration.json", "w") as f:
        json.dump({"seed": seeds[0], "temperature": seed0_temp,
                   "method": "validation-set temperature scaling"}, f, indent=2)

    summary = {
        "dataset": {"manifest": str(manifest), "n_images": int(len(df)),
                     "class_counts": df["class"].value_counts().to_dict(),
                     "split_counts": df["split"].value_counts().to_dict(),
                     "leakage_diagnostics": diagnostics},
        "model": {"parameters": n_params, "macs": macs},
        "seeds": seeds,
        "aggregate": agg,
        "seed0_temperature": seed0_temp,
        "note": "Primary accuracy is mean±std over independent seeds; seed-0 confusion matrix is illustrative.",
    }
    with open(OUT_DIR / "vision_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
