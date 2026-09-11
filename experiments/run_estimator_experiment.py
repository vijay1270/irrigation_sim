"""Compare causal virtual-sensing strategies under a sensor fault."""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sensors.generate import generate_trace
from sensors.faults import inject_drift, inject_stuck_at
from sensors.calibrate import VirtualEstimator
from sensors.state_estimator import SoilMoistureObserver

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs"; OUT.mkdir(exist_ok=True)
DT_MIN = 5


def run(seed=0, fault_type="drift"):
    df = generate_trace(duration_hours=120, dt_minutes=DT_MIN, seed=seed)
    t = df.t_hours.values
    gt = df.moisture_gt.values
    onset = 72.0
    raw = df.moisture_raw.values.copy()
    if fault_type == "drift":
        faulted, mask = inject_drift(raw, t, onset_hour=onset, rate_per_hour=0.35)
    else:
        faulted, mask = inject_stuck_at(raw, t, onset_hour=onset, duration_hours=36)
    temp = df.temp_raw.values; hum = df.humidity_raw.values; ec = df.ec_raw.values
    commission = t < onset

    ridge = VirtualEstimator(alpha=2.0, trailing_window=max(4, int(6 * 60 / DT_MIN)))
    ridge.fit(t[commission], [temp[commission], hum[commission], ec[commission]],
              target_clean=gt[commission], pre_fault_history=gt[commission])
    # Detector uses a simple residual threshold; once detected, the estimator
    # recursively consumes its own prior estimate.
    residual = np.zeros(len(t)); flags = np.zeros(len(t), dtype=bool)
    pred_ridge = np.zeros(len(t)); history = list(gt[commission][-72:])
    detected = False
    for i in range(len(t)):
        pred_ridge[i] = ridge.predict_one(t[i], [temp[i], hum[i], ec[i]], history)
        residual[i] = faulted[i] - pred_ridge[i] if np.isfinite(faulted[i]) else np.inf
        if abs(residual[i]) > 2.0:
            detected = True
        flags[i] = detected and t[i] >= onset
        history.append(float(faulted[i]) if np.isfinite(faulted[i]) and not flags[i] else float(pred_ridge[i]))

    obs = SoilMoistureObserver(initial_moisture=gt[0], gain=0.25)
    pred_phys = np.zeros(len(t))
    scheduled_irrig = set(np.round(np.arange(6.0, 120.0, 24.0), 3))
    # Process model receives environmental observations plus the actuator
    # schedule known to the controller in this offline reconstruction test.
    for i in range(len(t)):
        if i == 0:
            pred_phys[i] = obs.state
        else:
            pred_phys[i] = obs.predict(temp[i], hum[i], t[i], rain_mm=0, dt_h=DT_MIN / 60)
            if any(abs(float(t[i]) - e) < DT_MIN / 120 for e in scheduled_irrig):
                obs.apply_irrigation(10.0)
            if not flags[i] and np.isfinite(faulted[i]):
                obs.update(faulted[i], flagged=False)
            else:
                obs.update(None, flagged=True)

    eval_mask = mask
    rows = []
    for name, pred in [("Causal Ridge", pred_ridge), ("Physics-informed observer", pred_phys)]:
        rmse = float(np.sqrt(np.mean((pred[eval_mask] - gt[eval_mask]) ** 2)))
        mae = float(np.mean(np.abs(pred[eval_mask] - gt[eval_mask])))
        rows.append({"estimator": name, "fault_type": fault_type, "rmse": rmse, "mae": mae})
    return df, faulted, gt, t, mask, pred_ridge, pred_phys, pd.DataFrame(rows)


def main():
    records=[]
    first=None
    for seed in range(5):
        for ft in ["drift", "stuck_at"]:
            out = run(seed, ft)
            records.extend(out[-1].to_dict("records"))
            if first is None: first=out
    table = pd.DataFrame(records).groupby("estimator").agg(rmse_mean=("rmse","mean"), rmse_std=("rmse","std"), mae_mean=("mae","mean"), mae_std=("mae","std")).reset_index()
    table.to_csv(OUT / "table_estimator_comparison.csv", index=False)
    _, _, gt, t, mask, pr, pp, _ = first
    fig, ax = plt.subplots(figsize=(9,4.5))
    ax.plot(t, gt, label="Ground truth")
    ax.plot(t, pr, label="Causal Ridge")
    ax.plot(t, pp, label="Physics-informed observer")
    ax.axvline(t[np.where(mask)[0][0]], linestyle=":", label="Fault onset")
    ax.set_xlabel("Time (h)"); ax.set_ylabel("Soil moisture (% VWC)")
    ax.set_title("Causal virtual-sensing comparison under fault")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT / "fig10_estimator_comparison.png", dpi=180); plt.close(fig)
    print(table.to_string(index=False))

if __name__ == "__main__": main()
