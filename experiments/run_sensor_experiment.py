"""
experiments/run_sensor_experiment.py

Produces:
  outputs/fig2_drift_calibration.png
  outputs/fig3_fault_detection_scores.png
  outputs/table3_fault_detection.csv          (aggregate point estimates, backward compat)
  outputs/table3_fault_detection_with_ci.csv  (mean ± std across 200 trials per metric)
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sensors.generate import generate_trace, inject_rain_event
from sensors.faults import apply_fault, FAULT_TYPES
from sensors import detect
from sensors.calibrate import VirtualEstimator

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
DT_MIN = 5


# ---------------------------------------------------------------------------
# Fig 2 + drift RMSE reduction
# ---------------------------------------------------------------------------
def run_drift_calibration_scenario(seed=1):
    # 96h trace (vs. the paper's 72h) so the drift-onset point has a full
    # prior diurnal cycle of post-transient history for the "same-timeyesterday" drift reference (see sensors/detect.py) to compare against.
    df = generate_trace(duration_hours=96, dt_minutes=DT_MIN, seed=seed)
    t_hours = df["t_hours"].values
    raw = df["moisture_raw"].values.copy()
    gt = df["moisture_gt"].values

    onset_hour = 48.0
    faulted, fault_mask = apply_fault(raw, t_hours, "drift", onset_hour, rate_per_hour=0.35)

    drift_flags = detect.detect_drift(faulted, t_hours, DT_MIN, persistence_hours=2.0)
    drift_flags_after_onset = drift_flags & (t_hours >= onset_hour)
    detect_idx = (np.argmax(drift_flags_after_onset) if drift_flags_after_onset.any()
                  else len(t_hours) - 1)
    detection_latency_hours = (t_hours[detect_idx] - onset_hour
                                if drift_flags_after_onset.any() else np.nan)

    # Cross-sensor virtual estimator: use temp/humidity/EC as correlated channels
    temp, hum, ec = df["temp_raw"].values, df["humidity_raw"].values, df["ec_raw"].values
    commission_end = int(onset_hour * 60 / DT_MIN)  # pre-fault period = commissioning data
    ve = VirtualEstimator(alpha=1.0, trailing_window=int(6 * 60 / DT_MIN))
    ve.fit(t_hours[:commission_end], [temp[:commission_end], hum[:commission_end], ec[:commission_end]],
           target_clean=gt[:commission_end], pre_fault_history=raw[:commission_end])

    calibrated = faulted.copy()
    post_detect_mask = np.zeros_like(fault_mask)
    if drift_flags_after_onset.any():
        post_detect_mask[detect_idx:] = fault_mask[detect_idx:]
        # Causal reconstruction: after the detector fires, the estimator
        # recursively uses its own prior estimate rather than future faulted
        # samples.
        pred = ve.predict_sequence_causal(
            t_hours, [temp, hum, ec], raw,
            fault_flags=post_detect_mask,
            initial_history=raw[:commission_end])
        calibrated[post_detect_mask] = pred[post_detect_mask]

    if post_detect_mask.any():
        rmse_raw = float(np.sqrt(np.mean((faulted[post_detect_mask] - gt[post_detect_mask]) ** 2)))
        rmse_calibrated = float(np.sqrt(np.mean((calibrated[post_detect_mask] - gt[post_detect_mask]) ** 2)))
    else:
        rmse_raw = rmse_calibrated = np.nan

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(t_hours, gt, label="Ground-truth moisture (reference)", color="green", lw=1.5)
    ax.plot(t_hours, faulted, label="Raw sensor reading (drift injected)", color="red",
            ls="--", lw=1)
    ax.plot(t_hours, calibrated, label="Self-calibrated estimate (proposed)", color="blue", lw=1.3)
    ax.axvline(onset_hour, color="gray", ls=":", label="drift onset")
    if drift_flags_after_onset.any():
        ax.axvline(t_hours[detect_idx], color="black", ls=":",
                   label=f"fault flagged (latency={detection_latency_hours:.1f}h)")
    ax.set_xlabel("Time (hours)"); ax.set_ylabel("Volumetric soil moisture (%)")
    ax.set_title("Simulated 96h soil-moisture trace, gradual drift fault")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig2_drift_calibration.png"), dpi=150)
    plt.close(fig)

    return dict(detection_latency_hours=detection_latency_hours,
                rmse_raw=rmse_raw, rmse_calibrated=rmse_calibrated)


# ---------------------------------------------------------------------------
# Fig 3 / Table III: fault-detection P/R/F1 across all 5 fault types, N>=200 trials
# UPDATED: also collect per-trial precision/recall/f1/fa_rate for mean±std
# ---------------------------------------------------------------------------
def run_fault_detection_trials(n_trials=200):
    # Per-trial accumulators: lists of per-trial metric values
    per_trial = {ft: {"precision": [], "recall": [], "f1": [], "fa_rate": [], "latencies": []}
                 for ft in FAULT_TYPES}
    # Cumulative totals for the classic aggregate estimate (backward compat)
    totals = {ft: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for ft in FAULT_TYPES}

    for trial in range(n_trials):
        rng = np.random.default_rng(1000 + trial)
        # 96h trace: gives drift a full prior diurnal cycle of post-transient
        # history to compare against (see sensors/detect.py detect_drift).
        df = generate_trace(duration_hours=96, dt_minutes=DT_MIN, seed=1000 + trial)
        t_hours = df["t_hours"].values
        onset = rng.uniform(48, 80)
        baseline_std = detect.estimate_baseline_noise(df["moisture_raw"].values[:int(6 * 60 / DT_MIN)])

        for ft in FAULT_TYPES:
            raw = df["moisture_raw"].values.copy()
            if ft == "drift":
                faulted, mask = apply_fault(raw, t_hours, ft, onset, rate_per_hour=rng.uniform(0.2, 0.6))
                flags = detect.detect_drift(faulted, t_hours, DT_MIN, persistence_hours=2.0)
                # only evaluate P/R/F1 from t>=24h onward: the drift detector's
                # 24h "same-time-yesterday" reference is undefined before that,
                # so earlier samples are neither a true nor a false anything
                eval_mask = t_hours >= 24.0
                mask, flags = mask & eval_mask, flags & eval_mask
            elif ft == "stuck_at":
                faulted, mask = apply_fault(raw, t_hours, ft, onset, duration_hours=rng.uniform(6, 14))
                flags = detect.detect_stuck_at(faulted, DT_MIN, persistence_hours=2.0)
            elif ft == "spike":
                faulted, mask = apply_fault(raw, t_hours, ft, onset, magnitude=rng.uniform(5, 12), rng=rng)
                # occasionally add a legitimate rain event to test the guard
                if rng.uniform() < 0.3:
                    dfr = inject_rain_event(pd.DataFrame({"t_hours": t_hours,
                                                           "humidity_raw": df["humidity_raw"].values,
                                                           "ec_raw": df["ec_raw"].values,
                                                           "moisture_raw": faulted}),
                                             onset_hour=rng.uniform(1, 45))
                    faulted = dfr["moisture_raw"].values
                    hum_for_guard, ec_for_guard = dfr["humidity_raw"].values, dfr["ec_raw"].values
                else:
                    hum_for_guard, ec_for_guard = df["humidity_raw"].values, df["ec_raw"].values
                flags = detect.detect_spike(faulted, humidity=hum_for_guard, ec=ec_for_guard, dt_minutes=DT_MIN)
            elif ft == "elevated_noise":
                faulted, mask = apply_fault(raw, t_hours, ft, onset_hour=onset,
                                             baseline_noise_std=baseline_std,
                                             duration_hours=rng.uniform(6, 14),
                                             factor=rng.uniform(3, 5), rng=rng)
                flags = detect.detect_elevated_noise(faulted, DT_MIN, baseline_std, persistence_hours=2.0)
            elif ft == "complete_failure":
                faulted, mask = apply_fault(raw, t_hours, ft, onset, duration_hours=rng.uniform(4, 10))
                flags = detect.detect_complete_failure(faulted, DT_MIN, persistence_hours=0.5)
            else:
                continue

            tp = int(np.sum(flags & mask))
            fp = int(np.sum(flags & ~mask))
            fn = int(np.sum(~flags & mask))
            tn = int(np.sum(~flags & ~mask))

            # Cumulative totals
            totals[ft]["tp"] += tp
            totals[ft]["fp"] += fp
            totals[ft]["fn"] += fn
            totals[ft]["tn"] += tn

            # Per-trial metrics
            prec_trial = tp / max(tp + fp, 1)
            rec_trial = tp / max(tp + fn, 1)
            f1_trial = 2 * prec_trial * rec_trial / max(prec_trial + rec_trial, 1e-9)
            fa_trial = fp / max(fp + tn, 1)
            per_trial[ft]["precision"].append(prec_trial)
            per_trial[ft]["recall"].append(rec_trial)
            per_trial[ft]["f1"].append(f1_trial)
            per_trial[ft]["fa_rate"].append(fa_trial)

            onset_candidates = np.where(mask)[0]
            flag_candidates = np.where(flags & mask)[0]
            if len(onset_candidates) and len(flag_candidates):
                per_trial[ft]["latencies"].append(float(t_hours[flag_candidates[0]] - t_hours[onset_candidates[0]]))
            elif len(onset_candidates):
                per_trial[ft]["latencies"].append(np.nan)

    # --- Aggregate table (backward-compatible point estimates) ---
    rows = []
    for ft in FAULT_TYPES:
        r = totals[ft]
        precision = r["tp"] / max(r["tp"] + r["fp"], 1)
        recall = r["tp"] / max(r["tp"] + r["fn"], 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        lat = np.asarray(per_trial[ft]["latencies"], dtype=float)
        fa = np.asarray(per_trial[ft]["fa_rate"], dtype=float)
        rows.append(dict(fault_type=ft, precision=precision, recall=recall, f1=f1,
                         mean_detection_latency_h=float(np.nanmean(lat)) if np.isfinite(lat).any() else np.nan,
                         false_alarm_rate=float(np.mean(fa))))

    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT_DIR, "table3_fault_detection.csv"), index=False)

    # --- NEW: per-trial mean ± std table ---
    ci_rows = []
    for ft in FAULT_TYPES:
        pt = per_trial[ft]
        lat = np.asarray(pt["latencies"], dtype=float)
        prec_arr = np.asarray(pt["precision"], dtype=float)
        rec_arr = np.asarray(pt["recall"], dtype=float)
        f1_arr = np.asarray(pt["f1"], dtype=float)
        fa_arr = np.asarray(pt["fa_rate"], dtype=float)
        ci_rows.append({
            "fault_type": ft,
            "precision_mean": float(np.mean(prec_arr)),
            "precision_std": float(np.std(prec_arr, ddof=1)),
            "recall_mean": float(np.mean(rec_arr)),
            "recall_std": float(np.std(rec_arr, ddof=1)),
            "f1_mean": float(np.mean(f1_arr)),
            "f1_std": float(np.std(f1_arr, ddof=1)),
            "latency_mean": float(np.nanmean(lat)) if np.isfinite(lat).any() else np.nan,
            "latency_std": float(np.nanstd(lat[np.isfinite(lat)], ddof=1)) if np.isfinite(lat).sum() > 1 else 0.0,
            "fa_rate_mean": float(np.mean(fa_arr)),
            "fa_rate_std": float(np.std(fa_arr, ddof=1)),
            "n_trials": n_trials,
        })

    ci_table = pd.DataFrame(ci_rows)
    ci_table.to_csv(os.path.join(OUT_DIR, "table3_fault_detection_with_ci.csv"), index=False)
    print("Saved table3_fault_detection_with_ci.csv")
    print(ci_table[["fault_type", "precision_mean", "precision_std", "recall_mean", "recall_std",
                     "f1_mean", "f1_std", "latency_mean", "latency_std", "fa_rate_mean", "fa_rate_std"]].to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(table))
    width = 0.25
    ax.bar(x - width, table["precision"], width, label="Precision")
    ax.bar(x, table["recall"], width, label="Recall")
    ax.bar(x + width, table["f1"], width, label="F1-score")
    ax.set_xticks(x); ax.set_xticklabels(table["fault_type"], rotation=15)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
    ax.set_title(f"Fault-detection performance across {n_trials} randomized trials/type")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig3_fault_detection_scores.png"), dpi=150)
    plt.close(fig)

    return table, ci_table


if __name__ == "__main__":
    drift_result = run_drift_calibration_scenario()
    print("Drift calibration scenario:", drift_result)
    table, ci_table = run_fault_detection_trials(n_trials=200)
    print(table)
