"""Temperature scaling and per-class calibration diagnostics for CNN confidence calibration."""
from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import minimize_scalar


def collect_logits(model, X, device="cpu"):
    xt = torch.tensor(X, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    model = model.to(device).eval()
    with torch.no_grad():
        logits = model(xt.to(device)).cpu().numpy()
    return logits


def fit_temperature(logits: np.ndarray, y: np.ndarray, min_temp: float = np.exp(-3.0)) -> float:
    """Fit scalar temperature T by minimizing validation NLL.

    Setting min_temp=1.0 enforces overconfidence-safe calibration (preventing
    logit sharpening T < 1.0 under temporal distribution shift).
    """
    logits = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)

    def nll(log_t):
        t = np.exp(log_t)
        z = logits / t
        z -= z.max(axis=1, keepdims=True)
        log_probs = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        return float(-log_probs[np.arange(len(y)), y].mean())

    lo = float(np.log(max(min_temp, 1e-3)))
    result = minimize_scalar(nll, bounds=(lo, 3.0), method="bounded")
    return float(max(min_temp, np.exp(result.x)))


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def per_class_calibration_metrics(y_true: np.ndarray, probs: np.ndarray,
                                  classes: list[str], n_bins: int = 10) -> dict:
    """Compute one-vs-rest ECE and Brier score per class plus overall NLL."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    nll = float(-np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)).mean())
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    class_ece = {}
    class_brier = {}
    for ci, cname in enumerate(classes):
        p_c = probs[:, ci]
        y_c = (y_true == ci).astype(float)
        ce = 0.0
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (p_c > lo) & (p_c <= hi) if lo > 0 else (p_c >= lo) & (p_c <= hi)
            if mask.any():
                ce += float(mask.mean()) * abs(float(y_c[mask].mean()) - float(p_c[mask].mean()))
        class_ece[cname] = float(ce)
        class_brier[cname] = float(np.mean((p_c - y_c) ** 2))
    return {"nll": nll, "class_ece": class_ece, "class_brier": class_brier}
