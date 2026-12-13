"""Recompute the numerical examples from the revised manuscript."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.compute_paired_stats import exact_signed_rank
from sensors.generate import generate_trace
from sensors.faults import apply_fault
from sensors.calibrate import VirtualEstimator
from sensors.detect import detect_drift

DATA = ROOT / "analysis" / "data"
OUT = ROOT / "outputs"


def drift_examples():
    df = generate_trace(duration_hours=96, dt_minutes=5, seed=1)
    t, gt = df.t_hours.values, df.moisture_gt.values
    inputs = [df[k].values for k in ("temp_raw", "humidity_raw", "ec_raw")]
    model = VirtualEstimator(alpha=1.0, trailing_window=72)
    train = t < 48
    model.fit(t[train], [c[train] for c in inputs], gt[train])
    for rate in (0.15, 0.35):
        raw, fault = apply_fault(df.moisture_raw.values.copy(), t, "drift", 48., rate_per_hour=rate)
        flags = detect_drift(raw, t, 5, persistence_hours=2.)
        alarm = t[flags & (t >= 48)][0]
        after = t >= alarm
        pred = model.predict_sequence_causal(t, inputs, raw, after)
        corrected = np.where(after, pred, raw)
        raw_error = np.sqrt(np.mean((raw[after] - gt[after]) ** 2))
        error = np.sqrt(np.mean((corrected[after] - gt[after]) ** 2))
        full = np.sqrt(np.mean((corrected[fault] - gt[fault]) ** 2))
        print(f"Drift {rate:.2f} points/h, alarm at {alarm:g} h. Post-alarm RMSE "
              f"{raw_error:.2f} → {error:.2f} points. Including delay {full:.2f} points.")
        pd.DataFrame(dict(time=t, truth=gt, raw=raw, corrected=corrected, flag=after)).to_csv(
            DATA / f"ramp{rate}.csv", index=False)


def paired_water():
    runs = pd.read_csv(OUT / "closed_loop_runs.csv")
    water = runs.pivot(index="seed", columns="controller", values="water_L_m2")
    diff = water.Proposed - water["Sensor + vision"]
    _, _, p = exact_signed_rank(diff)
    negative = runs.loc[runs.fault_type == "stuck_at_low", "seed"].unique()
    print(f"Full controller minus sensor plus vision, L/m²/week. Mean {diff.mean():+.2f}, "
          f"median {diff.median():+.2f}, higher in {(diff > 0).sum()}/{len(diff)} pairs, "
          f"negative bias mean {diff.loc[negative].mean():+.2f}, p = {p:.3f}.")


def image_predictions():
    data = pd.read_csv(DATA / "internal_predictions.csv")
    logits = data[["healthy_logit", "water_logit", "biotic_logit"]].values
    labels = data.label.map({"healthy": 0, "water_stressed": 1, "other_stress": 2}).values
    temp = pd.read_csv(OUT / "vision_multiseed_metrics.csv").set_index("seed").at[0, "temperature"]
    for name, scale in (("Raw", 1.), ("Scaled", temp)):
        p = softmax(logits / scale, axis=1)
        stress = p.argmax(1) == 1
        errors = (labels == 0) & stress
        hits = stress & (p[:, 1] > 0.70)
        print(f"{name}, seed 0. Healthy errors {errors.sum()}/{(labels == 0).sum()}, "
              f"mean stress confidence {p[errors, 1].mean():.1%}. At 0.70, "
              f"false positives {sum(hits & (labels == 0))}, true positives {sum(hits & (labels == 1))}.")
    external = pd.read_csv(DATA / "external_predictions.csv")
    print(f"External patches {len(external):,}. Healthy {(external.rgb == 0).sum():,}, "
          f"biotic {(external.rgb == 2).sum():,}, water-stressed {(external.rgb == 1).sum():,}.")


if __name__ == "__main__":
    drift_examples()
    paired_water()
    image_predictions()
