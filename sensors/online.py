"""Causal online sensor-health monitor used by the closed-loop simulator."""
from __future__ import annotations
from collections import deque
import numpy as np


class OnlineSensorHealthMonitor:
    """Causal residual + trend + stuck/noise/outlier detector."""
    def __init__(self, dt_hours, residual_threshold=2.0, persistence_hours=2.0,
                 stuck_window_hours=1.0, stuck_var_floor=0.015, spike_z=6.0,
                 drift_window_hours=4.0, drift_slope_threshold=0.010,
                 residual_noise_ratio=2.2, baseline_residual_std=0.55):
        self.dt_hours = dt_hours
        self.residual_threshold = residual_threshold
        self.persistence_samples = max(1, int(round(persistence_hours / dt_hours)))
        self.stuck_samples = max(3, int(round(stuck_window_hours / dt_hours)))
        self.drift_samples = max(6, int(round(drift_window_hours / dt_hours)))
        self.stuck_var_floor = stuck_var_floor
        self.spike_z = spike_z
        self.drift_slope_threshold = drift_slope_threshold
        self.residual_noise_threshold = residual_noise_ratio * baseline_residual_std
        self.values = deque(maxlen=max(self.stuck_samples, self.persistence_samples, self.drift_samples) + 5)
        self.residuals = deque(maxlen=self.drift_samples + 5)
        self.bad_run = 0
        x = np.arange(self.drift_samples, dtype=float)
        self._x_centered = x - x.mean()
        self._x_denom = float((self._x_centered ** 2).sum())

    def update(self, raw, virtual):
        value = float(raw) if np.isfinite(raw) else np.nan
        residual = np.nan if not np.isfinite(value) else value - float(virtual)
        missing = not np.isfinite(value)

        arr = np.asarray(self.values, dtype=float)
        res = np.asarray(self.residuals, dtype=float)
        stuck = spike = drift = elevated_noise = False
        if arr.size >= self.stuck_samples:
            recent = arr[-self.stuck_samples:]
            recent = recent[np.isfinite(recent)]
            if recent.size >= max(3, self.stuck_samples // 2):
                stuck = np.var(recent) < self.stuck_var_floor
                med = np.median(recent)
                mad = 1.4826 * np.median(np.abs(recent - med)) + 1e-6
                if np.isfinite(value):
                    spike = abs(value - med) / mad > self.spike_z

        if np.isfinite(residual):
            r = np.r_[res, residual]
            if r.size >= self.drift_samples:
                recent_r = r[-self.drift_samples:]
                slope = float(np.dot(self._x_centered, recent_r - recent_r.mean()) / self._x_denom)
                drift = slope > self.drift_slope_threshold and float(np.mean(recent_r[-4:])) > 0.20
                elevated_noise = float(np.std(recent_r)) > self.residual_noise_threshold
        model_bad = np.isfinite(residual) and abs(residual) > self.residual_threshold
        instantaneous_bad = missing or model_bad or stuck or spike or drift or elevated_noise
        self.bad_run = self.bad_run + 1 if instantaneous_bad else 0
        fault = self.bad_run >= self.persistence_samples or missing

        self.values.append(value)
        if np.isfinite(residual):
            self.residuals.append(residual)
        return bool(fault), float(residual) if np.isfinite(residual) else np.nan, {
            "instantaneous_bad": bool(instantaneous_bad),
            "missing": bool(missing), "residual_bad": bool(model_bad),
            "stuck": bool(stuck), "spike": bool(spike), "drift": bool(drift),
            "elevated_noise": bool(elevated_noise), "fault": bool(fault)
        }
