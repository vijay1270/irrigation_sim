"""Reliability-aware multimodal irrigation controller.

The controller separates four concerns:
1) sensor health -> reliability/confidence,
2) virtual sensing when a measurement is unreliable,
3) multimodal crop-stress evidence,
4) hysteresis/cooldown to prevent rapid actuator cycling.

Parameters are simulation defaults and are reported as such. They are not
presented as field-calibrated constants.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


def reliability_from_residual(residual: float | None, sigma: float = 1.5,
                              floor: float = 0.05) -> float:
    """Map residual magnitude to a smooth confidence weight."""
    if residual is None or not math.isfinite(residual):
        return float(floor)
    return float(max(floor, min(1.0, math.exp(-abs(residual) / max(sigma, 1e-6)))))


def ec_penalty(ec_value, ec_safe_threshold=1.8, scale=1.0):
    return max(0.0, (float(ec_value) - ec_safe_threshold)) * scale


def f_duration(E_t, base_minutes=5.0, gain_minutes=18.0, max_minutes=15.0):
    return min(max_minutes, base_minutes + gain_minutes * max(float(E_t), 0.0))


@dataclass
class FusionParams:
    alpha: float = 1.0
    beta: float = 0.45
    gamma: float = 0.30
    theta_on: float = 0.18
    cooldown_hours: float = 4.0
    m_target: float = 42.0
    ec_safe_threshold: float = 1.8


class ReliabilityFusionController:
    def __init__(self, params: FusionParams | None = None):
        self.p = params or FusionParams()
        self.w = {"moisture": 1.0, "ec": 1.0}
        self.t_last_irrigation = -1e9

    def _update_weight(self, previous, flagged, residual):
        if flagged:
            return max(0.05, 0.5 * reliability_from_residual(residual, sigma=1.5))
        # slow recovery prevents a one-sample clear from instantly restoring trust
        return min(1.0, previous + 0.10)

    def step(self, t_hour, raw_moisture, virtual_moisture, moisture_flag,
             raw_ec, virtual_ec, ec_flag, cnn_class, cnn_confidence,
             moisture_residual=None):
        self.w["moisture"] = self._update_weight(self.w["moisture"], moisture_flag, moisture_residual)
        if moisture_flag:
            s_hat_m = float(virtual_moisture)
        else:
            s_hat_m = float(raw_moisture)

        self.w["ec"] = self._update_weight(self.w["ec"], ec_flag, None)
        s_hat_ec = float(virtual_ec if ec_flag else raw_ec)

        # One physical moisture probe is available in this simulation. Its
        # reliability determines whether the raw value or virtual estimate is used.
        # Keep reconstructed measurements inside physically meaningful limits
        # so a transiently poor regression prediction cannot command an
        # unbounded actuator duration.
        M_t = float(min(55.0, max(10.0, s_hat_m)))
        stress_indicator = 1.0 if cnn_class == "water_stressed" else 0.0
        vision_evidence = float(max(0.0, min(1.0, cnn_confidence))) * stress_indicator
        E_t = (self.p.alpha * (1.0 - M_t / self.p.m_target)
               + self.p.beta * vision_evidence
               - self.p.gamma * ec_penalty(s_hat_ec, self.p.ec_safe_threshold))
        E_t = float(min(1.5, max(-1.0, E_t)))

        since_last = t_hour - self.t_last_irrigation
        if E_t > self.p.theta_on and since_last >= self.p.cooldown_hours:
            u_t = "ON"
            duration = f_duration(E_t)
            self.t_last_irrigation = t_hour
        else:
            u_t = "OFF"
            duration = 0.0

        return {
            "t": float(t_hour), "u": u_t, "d": float(duration), "E": float(E_t),
            "M": float(M_t), "w_moisture": float(self.w["moisture"]),
            "w_ec": float(self.w["ec"]), "s_hat_moisture": float(s_hat_m),
            "s_hat_ec": float(s_hat_ec), "vision_evidence": float(vision_evidence),
        }
