"""
sensors/faults.py

Implements the five fault modes described in Section IV-A of the paper:
gradual drift, stuck-at, spike/outlier, elevated noise, complete failure.
"""
import numpy as np


def inject_drift(raw, t_hours, onset_hour, rate_per_hour=0.35):
    """Linearly growing positive offset starting at onset_hour."""
    out = raw.copy()
    mask = t_hours >= onset_hour
    out[mask] += rate_per_hour * (t_hours[mask] - onset_hour)
    return out, mask


def inject_stuck_at(raw, t_hours, onset_hour, duration_hours=10):
    """Freeze signal at its value-at-onset for the fault duration."""
    out = raw.copy()
    onset_idx = int(np.searchsorted(t_hours, onset_hour))
    end_hour = onset_hour + duration_hours
    mask = (t_hours >= onset_hour) & (t_hours < end_hour)
    if onset_idx < len(raw):
        frozen_value = raw[onset_idx]
        out[mask] = frozen_value
    return out, mask


def inject_spike(raw, t_hours, onset_hour, n_spikes=4, magnitude=8.0, rng=None):
    """A handful of short single/few-sample deviations within a window."""
    rng = rng or np.random.default_rng()
    out = raw.copy()
    mask = np.zeros_like(raw, dtype=bool)
    window_mask = (t_hours >= onset_hour) & (t_hours < onset_hour + 6)
    idxs = np.where(window_mask)[0]
    if len(idxs) == 0:
        return out, mask
    chosen = rng.choice(idxs, size=min(n_spikes, len(idxs)), replace=False)
    for idx in chosen:
        sign = rng.choice([-1, 1])
        out[idx] += sign * magnitude * rng.uniform(0.6, 1.4)
        mask[idx] = True
    return out, mask


def inject_elevated_noise(raw, t_hours, baseline_noise_std, onset_hour,
                           duration_hours=10, factor=4.0, rng=None):
    """Multiply the residual noise term by `factor` for the fault window."""
    rng = rng or np.random.default_rng()
    out = raw.copy()
    mask = (t_hours >= onset_hour) & (t_hours < onset_hour + duration_hours)
    extra_std = baseline_noise_std * np.sqrt(max(factor ** 2 - 1, 0))
    out[mask] += rng.normal(0, extra_std, size=mask.sum())
    return out, mask


def inject_complete_failure(raw, t_hours, onset_hour, duration_hours=8):
    """Replace samples with NaN for the fault window (simulates missing/error codes)."""
    out = raw.copy()
    mask = (t_hours >= onset_hour) & (t_hours < onset_hour + duration_hours)
    out[mask] = np.nan
    return out, mask


FAULT_TYPES = ["drift", "stuck_at", "spike", "elevated_noise", "complete_failure"]


def apply_fault(raw, t_hours, fault_type, onset_hour, rng=None, **kwargs):
    rng = rng or np.random.default_rng()
    if fault_type == "drift":
        return inject_drift(raw, t_hours, onset_hour, **kwargs)
    elif fault_type == "stuck_at":
        return inject_stuck_at(raw, t_hours, onset_hour, **kwargs)
    elif fault_type == "spike":
        return inject_spike(raw, t_hours, onset_hour, rng=rng, **kwargs)
    elif fault_type == "elevated_noise":
        return inject_elevated_noise(raw, t_hours, onset_hour=onset_hour, rng=rng, **kwargs)
    elif fault_type == "complete_failure":
        return inject_complete_failure(raw, t_hours, onset_hour, **kwargs)
    else:
        raise ValueError(f"unknown fault type {fault_type}")
