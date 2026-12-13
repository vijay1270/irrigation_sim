"""Causal virtual-sensor estimators.

A compact autoregressive Ridge model is fitted on a clean commissioning
window. At runtime it uses only current correlated measurements and prior safe
moisture estimates, so it can reconstruct a rejected sensor value without
looking into the future.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge


def _feature_row(t_hour, correlated_values, history, trailing_window=72):
    tod = (float(t_hour) % 24.0) / 24.0 * 2 * np.pi
    hist = np.asarray(history, dtype=float)
    hist = hist[np.isfinite(hist)]
    last = float(hist[-1]) if hist.size else 42.0
    recent = hist[-trailing_window:] if hist.size else np.asarray([], dtype=float)
    recent_mean = float(np.mean(recent)) if recent.size else last
    delta = float(last - hist[-2]) if hist.size >= 2 else 0.0
    return np.asarray([np.sin(tod), np.cos(tod), *[float(v) for v in correlated_values],
                       last, recent_mean, delta], dtype=float)


def _build_training_features(t_hours, correlated_channels, target_clean, trailing_window):
    y = np.asarray(target_clean, dtype=float)
    rows = []
    for i, t in enumerate(t_hours):
        rows.append(_feature_row(t, [ch[i] for ch in correlated_channels], y[:i], trailing_window))
    return np.vstack(rows)


class VirtualEstimator:
    def __init__(self, alpha=1.0, trailing_window=72):
        self.model = Ridge(alpha=alpha)
        self.trailing_window = trailing_window
        self.fitted = False
        self.default_value = 42.0
        self.clip_min = 8.0
        self.clip_max = 55.0

    def fit(self, t_hours, correlated_channels, target_clean, pre_fault_history=None):
        y = np.asarray(target_clean, dtype=float)
        X = _build_training_features(t_hours, correlated_channels, y, self.trailing_window)
        good = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
        self.model.fit(X[good], y[good])
        self.default_value = float(np.median(y[good]))
        self.fitted = True
        return self

    def predict_one(self, t_hour, correlated_values, history):
        if not self.fitted:
            raise RuntimeError("VirtualEstimator must be fitted before prediction")
        x = _feature_row(t_hour, correlated_values, history, self.trailing_window)
        pred = float(np.dot(self.model.coef_.ravel(), x) + float(self.model.intercept_))
        return float(np.clip(pred, self.clip_min, self.clip_max))

    def predict_sequence_causal(self, t_hours, correlated_channels, raw_observations,
                                fault_flags=None, initial_history=None):
        raw = np.asarray(raw_observations, dtype=float)
        n = len(raw)
        flags = np.zeros(n, dtype=bool) if fault_flags is None else np.asarray(fault_flags, dtype=bool)
        history = list(np.asarray(initial_history if initial_history is not None else [], dtype=float))
        out = np.full(n, np.nan)
        for i in range(n):
            corr = [float(ch[i]) for ch in correlated_channels]
            pred = self.predict_one(t_hours[i], corr, history)
            out[i] = pred
            history.append(float(raw[i]) if (not flags[i] and np.isfinite(raw[i])) else pred)
        return out


def confidence_weight(residual_history, scale=1.5, floor=0.05):
    resid = np.asarray(residual_history, dtype=float)
    resid = resid[np.isfinite(resid)]
    if len(resid) == 0:
        return 1.0
    rmse = float(np.sqrt(np.mean(resid[-12:] ** 2)))
    return float(np.clip(np.exp(-rmse / max(scale, 1e-6)), floor, 1.0))
