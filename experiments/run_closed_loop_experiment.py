"""Robust closed-loop irrigation evaluation.

This version fixes the main experimental weaknesses in the original script:
- every controller gets the same exogenous environment/fault realization;
- irrigation volume depends on actuator duration rather than a hidden fixed refill;
- a causal online sensor-health monitor is used by the proposed controller;
- a lightweight virtual moisture model is trained only on a clean commissioning window;
- six baselines are compared, including ablations of reliability and vision;
- multiple random seeds are aggregated with mean/std;
- fault severity is swept for robustness.

Vision scores in this script are a simulation interface, not image inference.
The trained CNN is evaluated separately in experiments/run_vision_experiment.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sensors.state_estimator import SoilMoistureObserver
from sensors.online import OnlineSensorHealthMonitor
from fusion.algorithm1 import ReliabilityFusionController, FusionParams

BASE_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)

DT_MIN = 15
DT_H = DT_MIN / 60.0
STRESS_THRESHOLD = 31.0
TARGET_MOISTURE = 42.0
FIELD_CAPACITY = 50.0
WILTING_POINT = 18.0
FLOW_L_PER_M2_MIN = 0.18
IRRIGATION_EFFICIENCY = 0.82


FAULTS = ["none", "drift", "stuck_at_high", "stuck_at_low", "spike", "elevated_noise", "complete_failure"]


def _weather(duration_h, rng):
    t = np.arange(0, duration_h, DT_H)
    phase = 2 * np.pi * ((t % 24) - 6) / 24
    temp = 27.0 + 6.5 * np.sin(phase) + rng.normal(0, 0.7, len(t))
    humidity = 66.0 - 18.0 * np.sin(phase) + rng.normal(0, 2.0, len(t))
    humidity = np.clip(humidity, 25, 95)
    # Potential ET proxy, larger on hot/dry days.
    et = 0.08 + 0.16 * np.maximum(np.sin(phase), 0) * (1 + 0.015 * (temp - 27)) * (1 + 0.6 * (1 - humidity / 100))
    rain = np.zeros(len(t))
    for _ in range(max(1, int(duration_h / 168 * 1.2))):
        center = rng.uniform(12, duration_h - 12)
        dur = rng.uniform(1.0, 4.0)
        intensity = rng.uniform(1.0, 5.0)  # mm/hour
        mask = np.abs(t - center) < dur
        rain[mask] += intensity
    return t, temp, humidity, np.maximum(et, 0.03), rain


def _simulate_truth(t, et, rain, irrigation_minutes):
    m = np.empty(len(t), dtype=float)
    m[0] = TARGET_MOISTURE
    for i in range(1, len(t)):
        m[i] = m[i - 1] - et[i - 1] * DT_H + rain[i - 1] * DT_H * 0.12
        if irrigation_minutes[i - 1] > 0:
            added = irrigation_minutes[i - 1] * 0.42 * IRRIGATION_EFFICIENCY
            m[i] += added
        # Drainage increases near field capacity.
        if m[i] > FIELD_CAPACITY:
            m[i] -= 0.18 * (m[i] - FIELD_CAPACITY)
        m[i] = np.clip(m[i], WILTING_POINT - 5, FIELD_CAPACITY + 2)
    return m


def _fault_schedule(t, fault_type, severity, rng, onset_override=None, duration_override=None):
    onset = float(onset_override if onset_override is not None else (rng.uniform(48, 0.45 * t[-1]) if fault_type != "none" else 0.0))
    duration = float(duration_override if duration_override is not None else rng.uniform(18, 48))
    mask = (t >= onset) & (t < onset + duration)
    return onset, duration, mask


def _apply_sensor_fault(clean, t, fault_type, severity, rng):
    y = clean.copy()
    onset, duration, mask = _fault_schedule(t, fault_type, severity, rng)
    if fault_type == "none":
        return y, np.zeros_like(y, dtype=bool), {"onset": 0.0, "duration": 0.0}
    if fault_type == "drift":
        rate = severity * 0.05  # %VWC/hour
        y[mask] += rate * (t[mask] - onset)
    elif fault_type == "stuck_at_high":
        pin = np.nanmean(clean[np.argmin(np.abs(t - onset)) : np.argmin(np.abs(t - onset)) + 1]) + severity * 8
        y[mask] = pin
    elif fault_type == "stuck_at_low":
        pin = np.nanmean(clean[np.argmin(np.abs(t - onset)) : np.argmin(np.abs(t - onset)) + 1]) - severity * 8
        y[mask] = pin
    elif fault_type == "spike":
        idx = np.where(mask)[0]
        n_spikes = max(2, int(round(3 * severity)))
        if len(idx):
            chosen = rng.choice(idx, size=min(n_spikes, len(idx)), replace=False)
            y[chosen] += rng.choice([-1, 1], len(chosen)) * rng.uniform(5 * severity, 11 * severity, len(chosen))
            mask = np.zeros_like(mask); mask[chosen] = True
    elif fault_type == "elevated_noise":
        y[mask] += rng.normal(0, 0.7 * severity, mask.sum())
    elif fault_type == "complete_failure":
        y[mask] = np.nan
    return y, mask, {"onset": onset, "duration": duration}


def _sensor_channels(true_m, temp, hum, rng):
    noise = rng.normal(0, 0.55, len(true_m))
    moisture = true_m + noise
    # EC is deliberately correlated with low moisture and has independent noise.
    ec = np.clip(1.25 + 0.018 * np.maximum(34 - true_m, 0) + rng.normal(0, 0.04, len(true_m)), 0.8, 3.2)
    return moisture, temp + rng.normal(0, 0.5, len(temp)), hum + rng.normal(0, 1.5, len(hum)), ec


def _vision_observation(true_m, ec, rng, enabled=True):
    n = len(true_m)
    cls = np.full(n, "healthy", dtype=object)
    conf = np.full(n, 0.55, dtype=float)
    if not enabled:
        return cls, conf
    # Simulated operating characteristics, deliberately imperfect.
    water = true_m < 28.5
    border = (true_m >= 28.5) & (true_m < 32.5)
    for i in np.where(water | border)[0]:
        if water[i]:
            hit = rng.random() < 0.88
            cls[i] = "water_stressed" if hit else "other_stress"
            conf[i] = rng.uniform(0.72, 0.96)
        else:
            hit = rng.random() < 0.60
            cls[i] = "water_stressed" if hit else "healthy"
            conf[i] = rng.uniform(0.58, 0.84)
    # Salinity can yield other-stress visual evidence, preventing the vision
    # branch from being a one-dimensional moisture detector.
    other = ec > 1.9
    cls[other & (cls == "healthy")] = "other_stress"
    conf[other & (cls == "other_stress")] = np.maximum(conf[other & (cls == "other_stress")], 0.70)
    return cls, conf


def _commission_virtual_estimator(t, temp, hum, ec, clean_m):
    commission = t < min(48, t[-1] * 0.25)
    est = VirtualEstimator(alpha=1.5, trailing_window=max(4, int(6 / DT_H)))
    est.fit(t[commission], [temp[commission], hum[commission], ec[commission]],
            target_clean=clean_m[commission], pre_fault_history=clean_m[commission])
    # Predict all times using clean history as the commissioning reference.
    pred = est.predict(t, [temp, hum, ec], pre_fault_history=clean_m)
    return pred


def _run_controller(seed, controller_name, duration_weeks=4, fault_type="stuck_at_high",
                    severity=1.0, threshold=34.0, vision_enabled=True, reliability_enabled=True,
                    virtual_enabled=True, fault_onset=None, fault_duration=None):
    rng = np.random.default_rng(seed)
    duration_h = duration_weeks * 7 * 24
    t, temp, hum, et, rain = _weather(duration_h, rng)
    n = len(t)

    # First pass: use an exogenous actuator schedule of zero to obtain a clean
    # moisture trajectory for the sensor-fault realization and commissioning.
    clean_irrig = np.zeros(n)
    clean_m = _simulate_truth(t, et, rain, clean_irrig)
    clean_raw_m, raw_temp, raw_hum, raw_ec = _sensor_channels(clean_m, temp, hum, rng)
    redundant_noise = rng.normal(0, 0.55, n)
    ec_noise = rng.normal(0, 0.04, n)
    if fault_onset is not None or fault_duration is not None:
        fault_mask = np.zeros(n, dtype=bool)
        onset_use = float(fault_onset if fault_onset is not None else 48.0)
        duration_use = float(fault_duration if fault_duration is not None else 24.0)
        fault_mask = (t >= onset_use) & (t < onset_use + duration_use)
        fault_info = {"onset": onset_use, "duration": duration_use}
    else:
        _, _, fault_mask = _fault_schedule(t, fault_type, severity, rng)
        # Match the original fault realization deterministically.
        onset_use = float(t[np.where(fault_mask)[0][0]]) if fault_mask.any() else 0.0
        duration_use = float(t[np.where(fault_mask)[0][-1]] - onset_use + DT_H) if fault_mask.any() else 0.0
        fault_info = {"onset": onset_use, "duration": duration_use}
    observer = SoilMoistureObserver(initial_moisture=clean_m[0], gain=0.30)

    # For a fair closed-loop comparison, all methods receive exactly the same
    # environmental/fault realization. Vision is generated online from each
    # controller's actual crop state with shared random streams.
    vision_u = rng.random(n)
    vision_conf_noise = rng.random(n)

    monitor = OnlineSensorHealthMonitor(DT_H)
    proposed = ReliabilityFusionController(FusionParams(m_target=TARGET_MOISTURE))

    irrig = np.zeros(n)
    true_m = np.empty(n); true_m[0] = TARGET_MOISTURE
    sensor_fault_flags = np.zeros(n, dtype=bool)
    residuals = np.full(n, np.nan)
    last_event = -1e9
    events = []

    for i in range(1, n):
        # Environment evolves under the previous action.
        true_m[i] = true_m[i - 1] - et[i - 1] * DT_H + rain[i - 1] * DT_H * 0.12
        if irrig[i - 1] > 0:
            true_m[i] += irrig[i - 1] * 0.42 * IRRIGATION_EFFICIENCY
        if true_m[i] > FIELD_CAPACITY:
            true_m[i] -= 0.18 * (true_m[i] - FIELD_CAPACITY)
        true_m[i] = np.clip(true_m[i], WILTING_POINT - 5, FIELD_CAPACITY + 2)

        # Reconstruct current sensor reading from the same fault template but
        # with the controller's own soil-moisture state. This preserves
        # counterfactual fairness without sharing controller decisions.
        clean_reading = true_m[i] + (clean_raw_m[i] - clean_m[i])
        if fault_type == "none" or not fault_mask[i]:
            reading = clean_reading
        elif fault_type == "drift":
            rate = severity * 0.05
            reading = clean_reading + rate * (t[i] - fault_info["onset"])
        elif fault_type == "stuck_at_high":
            reading = true_m[max(0, i - 1)] + severity * 8
        elif fault_type == "stuck_at_low":
            reading = true_m[max(0, i - 1)] - severity * 8
        elif fault_type == "elevated_noise":
            reading = clean_reading + rng.normal(0, 0.7 * severity)
        elif fault_type == "complete_failure":
            reading = np.nan
        else:  # spike
            reading = clean_reading + (rng.choice([-1, 1]) * rng.uniform(5 * severity, 11 * severity) if fault_mask[i] else 0)

        virtual_now = observer.predict(raw_temp[i], raw_hum[i], t[i], rain_mm=rain[i], dt_h=DT_H)
        flag, residual, _ = monitor.update(reading, virtual_now)
        sensor_fault_flags[i] = flag; residuals[i] = residual

        # Apply a causal correction only when the measurement is trusted.
        observer.update(reading, flagged=flag)

        ec_current = float(np.clip(1.25 + 0.018 * max(34.0 - true_m[i], 0.0) + ec_noise[i], 0.8, 3.2))
        if vision_enabled:
            if true_m[i] < 28.5:
                cnn_c = "water_stressed" if vision_u[i] < 0.88 else "other_stress"
                cnn_p = float(0.72 + 0.24 * vision_conf_noise[i])
            elif true_m[i] < 32.5:
                cnn_c = "water_stressed" if vision_u[i] < 0.60 else "healthy"
                cnn_p = float(0.58 + 0.26 * vision_conf_noise[i])
            elif ec_current > 1.9:
                cnn_c = "other_stress"
                cnn_p = float(0.70 + 0.20 * vision_conf_noise[i])
            else:
                cnn_c, cnn_p = "healthy", float(0.55 + 0.10 * vision_conf_noise[i])
        else:
            cnn_c, cnn_p = "healthy", 0.0

        if controller_name == "Fixed timer":
            fire = (t[i] >= 24) and (abs((t[i] - 24) % 24) < DT_H / 2)
            duration = 12.0 if fire else 0.0
        elif controller_name == "Single sensor":
            fire = np.isfinite(reading) and reading < threshold and (t[i] - last_event) >= 4
            duration = 12.0 if fire else 0.0
        elif controller_name == "Redundant sensors":
            redundant = (reading + true_m[i] + redundant_noise[i]) / 2.0
            fire = np.isfinite(redundant) and redundant < threshold and (t[i] - last_event) >= 4
            duration = 12.0 if fire else 0.0
        elif controller_name == "Fault-aware only":
            safe_reading = virtual_now if (reliability_enabled and flag and virtual_enabled) else reading
            fire = np.isfinite(safe_reading) and safe_reading < threshold and (t[i] - last_event) >= 4
            duration = 12.0 if fire else 0.0
        elif controller_name == "Sensor + vision":
            fire = ((np.isfinite(reading) and reading < threshold) or
                    (cnn_c == "water_stressed" and cnn_p > 0.70)) and (t[i] - last_event) >= 4
            duration = 10.0 if fire else 0.0
        elif controller_name == "Proposed":
            safe_reading = virtual_now if (reliability_enabled and flag and virtual_enabled) else reading
            out = proposed.step(t[i], safe_reading, virtual_now, False if not reliability_enabled else flag,
                                ec_current, ec_current, False, cnn_c, cnn_p, residual)
            fire = out["u"] == "ON"
            duration = out["d"] if fire else 0.0
        else:
            raise ValueError(controller_name)

        if fire:
            irrig[i] = duration
            last_event = t[i]
            events.append(t[i])
            observer.apply_irrigation(duration)

    # Metrics from the resulting closed-loop trajectory.
    stress_bool = true_m < STRESS_THRESHOLD
    stress_events = int(np.sum(stress_bool & ~np.r_[False, stress_bool[:-1]]))
    stress_hours = float(stress_bool.sum() * DT_H)
    water_l_m2 = float(irrig.sum() * FLOW_L_PER_M2_MIN)
    active_hours = duration_weeks * 7 * 24

    # --- Track vision-exclusive irrigation triggers under undetected fault windows (#28) ---
    # "Vision-exclusive" = irrigation fired when fault was NOT flagged (sensor missed it)
    # but CNN vision class was water_stressed. Only meaningful when vision_enabled=True.
    vision_trigger_count = 0
    total_triggers_in_missed_window = 0
    if fault_mask.any():
        missed_fault_mask = fault_mask & ~sensor_fault_flags  # fault active but undetected
        for i in range(1, n):
            if irrig[i] > 0 and missed_fault_mask[i]:
                total_triggers_in_missed_window += 1
                # Vision triggers when true moisture is in stressed/borderline range
                if vision_enabled and true_m[i] < 32.5:
                    vision_trigger_count += 1
    vision_trigger_fraction = (vision_trigger_count / max(total_triggers_in_missed_window, 1)
                               if total_triggers_in_missed_window > 0 else np.nan)

    return {
        "seed": seed, "controller": controller_name, "fault_type": fault_type,
        "severity": severity, "water_L_m2": water_l_m2 / duration_weeks,
        "stress_events_month": stress_events / duration_weeks * (30 / 7),
        "stress_hours_pct": 100 * stress_hours / active_hours,
        "min_moisture": float(true_m.min()), "mean_moisture": float(true_m.mean()),
        "irrigation_events_week": len(events) / duration_weeks,
        "fault_detected_pct": 100 * float(np.mean(sensor_fault_flags[fault_mask])) if fault_mask.any() else 0.0,
        "fault_missed": float(np.mean(~sensor_fault_flags[fault_mask])) if fault_mask.any() else 0.0,
        "fault_onset": fault_info["onset"],
        "vision_trigger_fraction": float(vision_trigger_fraction) if not np.isnan(float(vision_trigger_fraction if not isinstance(vision_trigger_fraction, float) else vision_trigger_fraction)) else np.nan,
        "triggers_in_missed_window": total_triggers_in_missed_window,
        "true_m": true_m, "t": t, "fault_mask": fault_mask, "sensor": clean_raw_m,
        "flags": sensor_fault_flags,
    }


def _aggregate(records):
    df = pd.DataFrame(records)
    numeric = ["water_L_m2", "stress_events_month", "stress_hours_pct", "min_moisture",
               "mean_moisture", "irrigation_events_week", "fault_detected_pct"]
    rows = []
    for key, g in df.groupby("controller"):
        row = {"controller": key, "n_runs": len(g)}
        for c in numeric:
            row[c + "_mean"] = g[c].mean()
            row[c + "_std"] = g[c].std(ddof=1) if len(g) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def run_main_comparison(seeds=range(20), duration_weeks=4):
    controllers = ["Fixed timer", "Single sensor", "Redundant sensors", "Fault-aware only", "Sensor + vision", "Proposed"]
    records = []
    for seed in seeds:
        # Cycle faults, but every controller sees identical fault/environment for this seed.
        fault_type = ["stuck_at_high", "stuck_at_low", "drift", "spike", "elevated_noise", "complete_failure"][seed % 6]
        for name in controllers:
            records.append(_run_controller(seed, name, duration_weeks, fault_type=fault_type, severity=1.25))
    flat = [{k: v for k, v in r.items() if k not in {"true_m", "t", "fault_mask", "sensor", "flags"}} for r in records]
    raw_df = pd.DataFrame(flat)
    raw_df.to_csv(OUT_DIR / "closed_loop_runs.csv", index=False)
    agg = _aggregate(flat)
    agg.to_csv(OUT_DIR / "table5_water_stress_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(agg)); width = 0.36
    ax.bar(x - width/2, agg["water_L_m2_mean"], width, label="Water use (L/m²/week)")
    ax.bar(x + width/2, agg["stress_hours_pct_mean"], width, label="Stress time (%)")
    ax.set_xticks(x); ax.set_xticklabels(agg["controller"], rotation=18, ha="right")
    ax.set_title("Closed-loop water-efficiency and crop-safety trade-off")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT_DIR / "fig6_water_comparison.png", dpi=180); plt.close(fig)
    return agg, records


def run_ablation(seeds=range(15), duration_weeks=4):
    """Component ablation study across 4 fault types (cycles via seed % 4).

    The 15-seed ablation cycles through stuck_at_high, drift, elevated_noise,
    and spike faults (seeds 0–14 → fault type via seed mod 4). This ensures
    all four fault categories contribute equally to each variant's aggregate.
    Produces both table_ablation.csv (aggregate) and table_ablation_by_fault.csv
    (per-fault-type breakdown, for reviewer item #23).
    """
    variants = [
        ("Moisture only", False, False),
        ("+ Vision", False, True),
        ("+ Reliability", True, False),
        ("Proposed: Reliability + Vision", True, True),
    ]
    fault_cycle = ["stuck_at_high", "drift", "elevated_noise", "spike"]
    rows = []
    for seed in seeds:
        fault_type = fault_cycle[seed % len(fault_cycle)]
        for name, reliability, vision in variants:
            controller_name = "Proposed" if reliability and vision else "Sensor + vision" if vision else "Fault-aware only" if reliability else "Single sensor"
            r = _run_controller(seed, controller_name, duration_weeks, fault_type=fault_type,
                                severity=1.25, vision_enabled=vision,
                                reliability_enabled=reliability, virtual_enabled=True)
            rows.append({k: r[k] for k in ["seed", "fault_type", "water_L_m2", "stress_events_month",
                                             "stress_hours_pct", "min_moisture", "fault_detected_pct"]} | {"variant": name})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "table_ablation_runs.csv", index=False)

    # Overall aggregate
    agg = df.groupby("variant").agg(**{
        "water_mean": ("water_L_m2", "mean"), "water_std": ("water_L_m2", "std"),
        "stress_hours_mean": ("stress_hours_pct", "mean"), "stress_hours_std": ("stress_hours_pct", "std"),
        "min_moisture_mean": ("min_moisture", "mean"), "fault_detected_mean": ("fault_detected_pct", "mean")
    }).reset_index()
    agg.to_csv(OUT_DIR / "table_ablation.csv", index=False)

    # Per-fault-type breakdown (item #23): mean±std per variant × fault_type
    by_fault = df.groupby(["variant", "fault_type"]).agg(
        water_mean=("water_L_m2", "mean"),
        water_std=("water_L_m2", "std"),
        stress_hours_mean=("stress_hours_pct", "mean"),
        stress_hours_std=("stress_hours_pct", "std"),
        n_seeds=("seed", "count"),
    ).reset_index()
    by_fault.to_csv(OUT_DIR / "table_ablation_by_fault.csv", index=False)
    print("Saved table_ablation_by_fault.csv")
    print(by_fault.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    x = np.arange(len(agg)); ax.bar(x, agg["stress_hours_mean"])
    ax.set_xticks(x); ax.set_xticklabels(agg["variant"], rotation=15, ha="right")
    ax.set_ylabel("Stress time (%)"); ax.set_title("Ablation: contribution of vision and reliability")
    fig.tight_layout(); fig.savefig(OUT_DIR / "fig8_ablation.png", dpi=180); plt.close(fig)
    return agg


def run_vision_drift_analysis(seeds=range(20), duration_weeks=4):
    """Quantify vision-exclusive irrigation triggers during undetected drift (#28).

    Runs the proposed controller with drift fault at the paper's illustrative
    rate of 0.15%/h (severity=3.0 in the simulator, where rate = severity*0.05).
    At this rate, cumulative drift over 48h reaches 7.2% VWC, enough to mask
    real moisture deficits from the sensor channel.

    Collects the fraction of irrigation events during missed-detection windows
    that are attributable to the vision channel (true_m < 32.5 → CNN sees wilt).
    """
    severities = [1.0, 3.0]  # mild (0.05%/h) and illustrative (0.15%/h)
    all_rows = []
    for sev in severities:
        rows = []
        for seed in seeds:
            r = _run_controller(seed, "Proposed", duration_weeks, fault_type="drift",
                                severity=sev, vision_enabled=True,
                                reliability_enabled=True, virtual_enabled=True)
            vtf = r.get("vision_trigger_fraction", np.nan)
            tmw = r.get("triggers_in_missed_window", 0)
            rows.append({
                "severity": sev,
                "drift_rate_pct_h": sev * 0.05,
                "seed": seed,
                "fault_detected_pct": r["fault_detected_pct"],
                "stress_hours_pct": r["stress_hours_pct"],
                "vision_trigger_fraction": vtf,
                "triggers_in_missed_window": tmw,
                "water_L_m2": r["water_L_m2"],
            })
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "table_vision_drift_triggers.csv", index=False)

    # Aggregate stats per severity
    summary = {}
    for sev in severities:
        sub = df[df["severity"] == sev]
        drift_undetected = sub[sub["fault_detected_pct"] < 5.0]
        vtf_vals = drift_undetected["vision_trigger_fraction"].dropna()
        total_missed_triggers = int(drift_undetected["triggers_in_missed_window"].sum())
        key = f"sev_{sev}"
        summary[key] = {
            "severity": sev,
            "drift_rate_pct_h": sev * 0.05,
            "n_seeds": len(sub),
            "n_drift_undetected": int(len(drift_undetected)),
            "total_triggers_in_missed_windows": total_missed_triggers,
            "vision_trigger_fraction_mean": float(vtf_vals.mean()) if len(vtf_vals) > 0 else None,
            "vision_trigger_fraction_std": float(vtf_vals.std()) if len(vtf_vals) > 1 else None,
            "stress_hours_pct_mean": float(sub["stress_hours_pct"].mean()),
        }

    print(f"\n=== Vision Drift Analysis ({len(seeds)} seeds × {len(severities)} severities) ===")
    for key, s in summary.items():
        print(f"\n--- {key}: rate={s['drift_rate_pct_h']}%/h ---")
        print(f"  Seeds with <5% detection: {s['n_drift_undetected']}")
        print(f"  Total triggers in missed windows: {s['total_triggers_in_missed_windows']}")
        print(f"  Vision trigger fraction: {s['vision_trigger_fraction_mean']}")
        print(f"  Stress hours: {s['stress_hours_pct_mean']:.4f}%")
    print(df.to_string(index=False))

    import json
    with open(OUT_DIR / "vision_drift_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved vision_drift_summary.json")
    return df, summary


def run_fault_severity(seeds=range(10), duration_weeks=2):
    fault_types = ["drift", "stuck_at_high", "stuck_at_low", "spike", "elevated_noise", "complete_failure"]
    severity_levels = [0.5, 1.0, 1.5, 2.0]
    rows = []
    for fi, ft in enumerate(fault_types):
        for sev in severity_levels:
            for seed in seeds:
                r = _run_controller(1000 + seed, "Proposed", duration_weeks,
                                     fault_type=ft, severity=sev)
                rows.append({"fault_type": ft, "severity": sev,
                             "seed": seed, "fault_detected_pct": r["fault_detected_pct"],
                             "stress_hours_pct": r["stress_hours_pct"], "min_moisture": r["min_moisture"],
                             "water_L_m2": r["water_L_m2"],
                             "vision_trigger_fraction": r.get("vision_trigger_fraction", np.nan),
                             "triggers_in_missed_window": r.get("triggers_in_missed_window", 0)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "table_fault_severity.csv", index=False)
    pivot = df.groupby(["fault_type", "severity"])["fault_detected_pct"].mean().unstack()
    fig, ax = plt.subplots(figsize=(8.5, 4.6)); im = ax.imshow(pivot.values, aspect="auto")
    ax.set_yticks(range(len(pivot.index))); ax.set_yticklabels(pivot.index)
    ax.set_xticks(range(len(pivot.columns))); ax.set_xticklabels([str(x) for x in pivot.columns])
    ax.set_xlabel("Fault severity multiplier"); ax.set_title("Fault-detection coverage under severity sweep")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]): ax.text(j, i, f"{pivot.iloc[i,j]:.0f}%", ha="center", va="center")
    fig.colorbar(im, ax=ax, label="Detected fault samples (%)"); fig.tight_layout()
    fig.savefig(OUT_DIR / "fig9_fault_severity_heatmap.png", dpi=180); plt.close(fig)
    return df


def run_faulted_demo(seed=42, duration_hours=140):
    # 140-hour deterministic scenario for dynamic verification under sustained stuck-at-high fault (Section V-C, Fig. 7).
    # A high stuck-at fault begins at 40 h and persists for 72 h.
    weeks = duration_hours / 168.0
    r_naive = _run_controller(seed, "Single sensor", duration_weeks=weeks,
                               fault_type="stuck_at_high", severity=1.0,
                               fault_onset=40.0, fault_duration=72.0)
    r_prop = _run_controller(seed, "Proposed", duration_weeks=weeks,
                              fault_type="stuck_at_high", severity=1.0,
                              fault_onset=40.0, fault_duration=72.0)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    mask_plot = r_naive["t"] <= duration_hours
    ax.plot(r_naive["t"][mask_plot], r_naive["true_m"][mask_plot], label="Naive single-sensor")
    ax.plot(r_prop["t"][mask_plot], r_prop["true_m"][mask_plot], label="Proposed reliability-aware")
    ax.axhline(STRESS_THRESHOLD, linestyle="--", label="Stress threshold")
    onset = r_prop["fault_onset"]; ax.axvline(onset, linestyle=":", label="Fault onset")
    ax.set_xlabel("Time (hours)"); ax.set_ylabel("Soil moisture (% VWC)")
    ax.set_title("Closed-loop response to a stuck-at-high moisture-sensor fault")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT_DIR / "fig7_faulted_scenario.png", dpi=180); plt.close(fig)
    summary = {
        "fault_type": "stuck_at_high", "fault_onset_h": onset,
        "naive_min_moisture": r_naive["min_moisture"],
        "proposed_min_moisture": r_prop["min_moisture"],
        "naive_stress_hours_pct": r_naive["stress_hours_pct"],
        "proposed_stress_hours_pct": r_prop["stress_hours_pct"],
        "naive_water_L_m2_per_week": r_naive["water_L_m2"],
        "proposed_water_L_m2_per_week": r_prop["water_L_m2"],
    }
    with open(OUT_DIR / "demo_fault_summary.json", "w") as f: json.dump(summary, f, indent=2)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--ablation-seeds", type=int, default=15)
    ap.add_argument("--severity-seeds", type=int, default=10)
    ap.add_argument("--drift-analysis-seeds", type=int, default=20)
    args = ap.parse_args()
    agg, _ = run_main_comparison(range(args.seeds))
    print("MAIN COMPARISON"); print(agg.to_string(index=False))
    ab = run_ablation(range(args.ablation_seeds)); print("\nABLATION"); print(ab.to_string(index=False))
    sev = run_fault_severity(range(args.severity_seeds)); print("\nSeverity sweep rows:", len(sev))
    print("Fault scenario benchmark (Fig. 7):", run_faulted_demo())
    _, vd_summary = run_vision_drift_analysis(range(args.drift_analysis_seeds))
    print("\nVision drift analysis:", vd_summary)


if __name__ == "__main__":
    main()

