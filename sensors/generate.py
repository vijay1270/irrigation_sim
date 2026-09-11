"""
sensors/generate.py

Synthetic soil-moisture / temperature / humidity / EC time-series generation.
No public dataset exists for "IoT soil-sensor faults with ground truth", so
synthetic generation is used here -- this mirrors the source paper's own
stated methodology (Section V: "No physical prototype was fabricated...").
"""
import numpy as np
import pandas as pd


def _ar1_noise(n, sigma, rho=0.85, rng=None):
    """Zero-mean AR(1) noise process with steady-state std ~= sigma."""
    rng = rng or np.random.default_rng()
    innov_sigma = sigma * np.sqrt(1 - rho ** 2)
    e = rng.normal(0, innov_sigma, size=n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = rho * x[t - 1] + e[t]
    return x


def generate_trace(duration_hours=72, dt_minutes=5, seed=0,
                    irrigation_events_hours=None, base_moisture=42.0):
    """
    Generate ground-truth + noisy sensor traces for one node.

    Returns a DataFrame indexed by hour with columns:
      moisture_gt, moisture_raw, temp_gt, temp_raw, humidity_gt, humidity_raw,
      ec_gt, ec_raw
    """
    rng = np.random.default_rng(seed)
    n = int(duration_hours * 60 / dt_minutes)
    t_hours = np.arange(n) * (dt_minutes / 60.0)

    # --- Soil moisture: diurnal ET draw-down + periodic irrigation refill ---
    if irrigation_events_hours is None:
        # default: once-daily irrigation (24h period) bringing moisture back
        # toward field capacity -- keeps the diurnal+irrigation baseline
        # cleanly periodic at 24h, which the drift detector's "same-timeyesterday" reference relies on
        irrigation_events_hours = np.arange(6, duration_hours, 24)

    moisture_gt = np.full(n, base_moisture, dtype=float)
    et_rate = 0.18  # %VWC per hour lost to evapotranspiration (daytime-weighted)
    for i in range(1, n):
        hour = t_hours[i]
        daytime_factor = 0.5 + 0.5 * np.sin((hour % 24 - 6) / 24 * 2 * np.pi)
        daytime_factor = max(daytime_factor, 0.05)
        moisture_gt[i] = moisture_gt[i - 1] - et_rate * daytime_factor * (dt_minutes / 60.0)
        # irrigation refill: any scheduled event within this dt step
        if np.any(np.abs(irrigation_events_hours - hour) < (dt_minutes / 60.0) / 2):
            moisture_gt[i] = min(base_moisture + rng.normal(0, 0.5), 48.0)
        moisture_gt[i] = np.clip(moisture_gt[i], 8.0, 50.0)

    moisture_noise = _ar1_noise(n, sigma=0.7, rho=0.8, rng=rng)  # ~0.5-1% VWC floor
    moisture_raw = moisture_gt + moisture_noise

    # --- Temperature: diurnal sinusoid ---
    temp_gt = 26 + 6 * np.sin((t_hours % 24 - 9) / 24 * 2 * np.pi) + 0.02 * t_hours * 0
    temp_noise = _ar1_noise(n, sigma=0.3, rho=0.7, rng=rng)
    temp_raw = temp_gt + temp_noise

    # --- Relative humidity: inversely correlated with temperature ---
    humidity_gt = 65 - 15 * np.sin((t_hours % 24 - 9) / 24 * 2 * np.pi)
    humidity_gt = np.clip(humidity_gt, 20, 95)
    humidity_noise = _ar1_noise(n, sigma=1.2, rho=0.75, rng=rng)
    humidity_raw = humidity_gt + humidity_noise

    # --- EC: loosely tracks moisture (salts concentrate as soil dries) ---
    ec_gt = 1.2 + 0.02 * (base_moisture - moisture_gt)
    ec_noise = _ar1_noise(n, sigma=0.03, rho=0.7, rng=rng)
    ec_raw = ec_gt + ec_noise

    df = pd.DataFrame({
        "t_hours": t_hours,
        "moisture_gt": moisture_gt, "moisture_raw": moisture_raw,
        "temp_gt": temp_gt, "temp_raw": temp_raw,
        "humidity_gt": humidity_gt, "humidity_raw": humidity_raw,
        "ec_gt": ec_gt, "ec_raw": ec_raw,
    })
    return df


def inject_rain_event(df, onset_hour, duration_hours=3, humidity_bump=20, ec_bump=-0.15):
    """Legitimate rain event: humidity + EC co-move -- used to test the
    rain-plausibility guard in the spike/outlier detector against false positives."""
    mask = (df["t_hours"] >= onset_hour) & (df["t_hours"] < onset_hour + duration_hours)
    df = df.copy()
    df.loc[mask, "humidity_raw"] += humidity_bump
    df.loc[mask, "ec_raw"] += ec_bump
    df.loc[mask, "moisture_raw"] += 4.0  # rain also wets the soil
    return df
