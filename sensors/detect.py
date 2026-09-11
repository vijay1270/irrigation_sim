"""
sensors/detect.py

Fault detection per Section IV-A:
 - Drift: EWMA residual vs. virtual (short-horizon) estimate, monotonic growth,
   persistence/dwell window (default 2h).
 - Stuck-at: rolling-window variance below a per-sensor floor for longer than
   the expected diurnal variability window.
 - Spike/outlier: Hampel identifier (median-based modified z-score), gated by
   a rain-plausibility check (humidity/EC co-movement).
 - Elevated noise: rolling std vs. commissioning-period baseline noise profile.
 - Complete failure: missing/NaN detection.

All five share a persistence/hysteresis dwell-time requirement.
"""
import numpy as np


def _dwell_filter(flag_series, dt_minutes, dwell_hours):
    """A fault is only confirmed once `flag_series` has been continuously True
    for at least dwell_hours. Returns the persistence-filtered boolean array."""
    dwell_samples = max(1, int(dwell_hours * 60 / dt_minutes))
    out = np.zeros_like(flag_series, dtype=bool)
    run = 0
    for i, f in enumerate(flag_series):
        run = run + 1 if f else 0
        if run >= dwell_samples:
            out[i] = True
    return out


def short_horizon_virtual_estimate(signal, window=6):
    """Simple short-horizon estimate: rolling median of the trailing window
    (stand-in for the cross-sensor regression estimate used during live
    residual computation before a fault is confirmed)."""
    n = len(signal)
    est = np.full(n, np.nan)
    for i in range(n):
        lo = max(0, i - window)
        seg = signal[lo:i] if i > 0 else signal[0:1]
        seg = seg[~np.isnan(seg)]
        est[i] = np.nanmedian(seg) if len(seg) else signal[i]
    return est


def _ewma_hours(signal, dt_minutes, tau_hours):
    """Exponential moving average with time constant tau_hours."""
    dt_h = dt_minutes / 60.0
    alpha = dt_h / (dt_h + tau_hours)
    n = len(signal)
    out = np.zeros(n)
    out[0] = signal[0] if not np.isnan(signal[0]) else 0.0
    for i in range(1, n):
        x = signal[i] if not np.isnan(signal[i]) else out[i - 1]
        out[i] = alpha * x + (1 - alpha) * out[i - 1]
    return out


def _rolling_mean(x, window):
    n = len(x)
    out = np.full(n, np.nan)
    csum = np.nancumsum(np.where(np.isnan(x), 0, x))
    cnt = np.cumsum(~np.isnan(x))
    for i in range(n):
        lo = max(0, i - window + 1)
        s = csum[i] - (csum[lo - 1] if lo > 0 else 0)
        c = cnt[i] - (cnt[lo - 1] if lo > 0 else 0)
        out[i] = s / c if c > 0 else np.nan
    return out


def detect_drift(signal, t_hours, dt_minutes, persistence_hours=2.0,
                  diurnal_lag_hours=24.0, smoothing_window_hours=1.0,
                  ewma_alpha=0.2, residual_threshold=1.6):
    """Short-horizon virtual estimate = signal value one diurnal cycle (24h)
    earlier. Since the field layer's baseline is diurnal + periodic
    irrigation, this "same-time-yesterday" reference tracks the repeating
    pattern without itself drifting, so a genuine gradual-drift fault shows
    up as a residual between today's value and yesterday's that grows and
    *persists* (Section IV-A's "persistently increasing EWMA residual"),
    while normal diurnal/irrigation transients -- which repeat from one day
    to the next -- mostly cancel out. Both today's and yesterday's readings
    are first rolling-averaged over `smoothing_window_hours` (noise
    decorrelates on a ~20-min timescale in this simulation, so window
    averaging materially reduces the residual's noise floor before the
    day-over-day comparison, rather than relying on the diff of two single
    noisy samples)."""
    n = len(signal)
    win = max(1, int(smoothing_window_hours * 60 / dt_minutes))
    smoothed = _rolling_mean(signal, win)
    lag_samples = int(diurnal_lag_hours * 60 / dt_minutes)

    residual = np.full(n, np.nan)
    residual[lag_samples:] = smoothed[lag_samples:] - smoothed[:-lag_samples]

    ewma = np.zeros(n)
    for i in range(n):
        if np.isnan(residual[i]):
            continue
        prev = ewma[i - 1] if i > 0 else 0.0
        ewma[i] = ewma_alpha * residual[i] + (1 - ewma_alpha) * prev

    raw_flag = np.zeros(n, dtype=bool)
    raw_flag[lag_samples:] = np.abs(ewma[lag_samples:]) > residual_threshold
    return _dwell_filter(raw_flag, dt_minutes, persistence_hours)


def detect_stuck_at(signal, dt_minutes, window_hours=1.0, var_floor=0.01,
                     persistence_hours=2.0):
    win = max(2, int(window_hours * 60 / dt_minutes))
    n = len(signal)
    rolling_var = np.full(n, np.nan)
    for i in range(win, n):
        seg = signal[i - win:i]
        seg = seg[~np.isnan(seg)]
        if len(seg) > 1:
            rolling_var[i] = np.var(seg)
    raw_flag = np.nan_to_num(rolling_var, nan=999) < var_floor
    return _dwell_filter(raw_flag, dt_minutes, persistence_hours)


def detect_spike(signal, humidity=None, ec=None, dt_minutes=5, window=11,
                  z_thresh=6.0, rain_guard=True):
    """Hampel identifier: median-based modified z-score in a short window."""
    n = len(signal)
    flag = np.zeros(n, dtype=bool)
    half = window // 2
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        seg = signal[lo:hi]
        seg = seg[~np.isnan(seg)]
        if len(seg) < 3 or np.isnan(signal[i]):
            continue
        med = np.median(seg)
        mad = np.median(np.abs(seg - med)) * 1.4826 + 1e-9
        z = abs(signal[i] - med) / mad
        flag[i] = z > z_thresh

    if rain_guard and humidity is not None and ec is not None:
        # co-movement of humidity (up) and EC (down/steady) -> plausible rain, suppress flag
        for i in range(n):
            if not flag[i]:
                continue
            lo, hi = max(0, i - half), min(n, i + half + 1)
            h_seg, e_seg = humidity[lo:hi], ec[lo:hi]
            h_seg, e_seg = h_seg[~np.isnan(h_seg)], e_seg[~np.isnan(e_seg)]
            if len(h_seg) > 2 and len(e_seg) > 2:
                humidity_rising = (h_seg[-1] - h_seg[0]) > 8
                ec_not_rising = (e_seg[-1] - e_seg[0]) < 0.02
                if humidity_rising and ec_not_rising:
                    flag[i] = False
    return flag  # spikes are point events; no dwell filter (single/few-sample by definition)


def detect_elevated_noise(signal, dt_minutes, baseline_std, window_hours=1.0,
                           ratio_thresh=1.8, persistence_hours=2.0):
    win = max(2, int(window_hours * 60 / dt_minutes))
    n = len(signal)
    rolling_std = np.full(n, np.nan)
    for i in range(win, n):
        seg = signal[i - win:i]
        seg = seg[~np.isnan(seg)]
        if len(seg) > 1:
            rolling_std[i] = np.std(seg)
    raw_flag = np.nan_to_num(rolling_std, nan=0) > (ratio_thresh * baseline_std)
    return _dwell_filter(raw_flag, dt_minutes, persistence_hours)


def detect_complete_failure(signal, dt_minutes, persistence_hours=0.5):
    raw_flag = np.isnan(signal)
    return _dwell_filter(raw_flag, dt_minutes, persistence_hours)


def estimate_baseline_noise(signal_clean_segment):
    """Commissioning-period baseline noise profile (std of a known-good segment)."""
    seg = signal_clean_segment[~np.isnan(signal_clean_segment)]
    return float(np.std(np.diff(seg))) / np.sqrt(2) if len(seg) > 1 else 0.5
