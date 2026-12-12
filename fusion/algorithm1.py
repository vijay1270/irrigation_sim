"""Reliability-aware multimodal irrigation controller.

The controller separates four concerns:
1) sensor health -> reliability/confidence weight w_t in [0.05, 1.0],
2) virtual sensing when a measurement is unreliable,
3) reliability-modulated multimodal crop-stress evidence E_t,
4) hysteresis/cooldown and salinity safety tapering.

Eq. (8) guarantees strict false-alarm immunity when the sensor is healthy
(w_moist = 1.0) and soil moisture is adequate (Delta M_norm = 0), because
beta_0 = 0.16 < theta_on = 0.20. When sensor credibility drops (w_moist < 1.0),
beta(w_t) = beta_0 + beta_u * (1 - w_moist) rises smoothly to 0.483 so vision
bridges fault-handover and missed-drift windows.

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


def ec_penalty(ec_value, ec_safe_threshold=1.8, ec_crit_threshold=3.0, scale=1.0):
    """Normalized EC penalty in [0, 1] per Eq. (8)."""
    if ec_crit_threshold is not None and ec_crit_threshold > ec_safe_threshold:
        return min(1.0, max(0.0, (float(ec_value) - ec_safe_threshold) / (ec_crit_threshold - ec_safe_threshold))) * scale
    return max(0.0, (float(ec_value) - ec_safe_threshold)) * scale


def salinity_safety_scale(moisture_vwc: float, floor_vwc: float = 32.5,
                          taper_width: float = 4.0) -> float:
    """Attenuate salinity deferral near physiological stress so EC never induces wilting."""
    return float(min(1.0, max(0.0, (float(moisture_vwc) - floor_vwc) / max(taper_width, 1e-6))))


def f_duration(E_t, base_minutes=5.0, gain_minutes=18.0, max_minutes=15.0):
    """Dynamic pulse duration f(E_t) in minutes per Eq. (9)."""
    return min(max_minutes, base_minutes + gain_minutes * max(float(E_t), 0.0))


@dataclass
class FusionParams:
    alpha: float = 1.00
    beta_0: float = 0.16
    beta_u: float = 0.34
    gamma: float = 0.30
    theta_on: float = 0.20
    cooldown_hours: float = 4.0
    m_target: float = 42.0
    ec_safe_threshold: float = 1.8
    ec_crit_threshold: float = 3.0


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
             moisture_residual=None, p_water_stress: float | None = None):
        """Execute one step of Reliability-Aware Fusion (Algorithm 1)."""
        self.w["moisture"] = self._update_weight(self.w["moisture"], moisture_flag, moisture_residual)
        if moisture_flag:
            s_hat_m = float(virtual_moisture)
        else:
            s_hat_m = float(raw_moisture)

        self.w["ec"] = self._update_weight(self.w["ec"], ec_flag, None)
        s_hat_ec = float(virtual_ec if ec_flag else raw_ec)

        # Eq. (7): Fused soil moisture estimate over moisture probe set.
        M_t = float(min(55.0, max(10.0, s_hat_m)))

        # Eq. (8): Calibrated visual posterior P(WaterStress | x_t)
        if p_water_stress is not None:
            vision_evidence = float(max(0.0, min(1.0, p_water_stress)))
        else:
            stress_indicator = 1.0 if cnn_class == "water_stressed" else 0.0
            vision_evidence = float(max(0.0, min(1.0, cnn_confidence))) * stress_indicator

        delta_m_norm = max(0.0, 1.0 - M_t / self.p.m_target)
        ec_pen_norm = (ec_penalty(s_hat_ec, self.p.ec_safe_threshold, self.p.ec_crit_threshold)
                       * salinity_safety_scale(M_t))

        # Reliability-modulated visual weighting: beta_0 < theta_on when w=1.0
        beta_eff = self.p.beta_0 + self.p.beta_u * (1.0 - self.w["moisture"])

        # Eq. (8): Normalized evidence score E_t in [0, 1]
        E_t = (self.p.alpha * delta_m_norm
               + beta_eff * vision_evidence
               - self.p.gamma * ec_pen_norm)
        E_t = float(min(1.0, max(0.0, E_t)))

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
            "w_ec": float(self.w["ec"]), "beta_eff": float(beta_eff),
            "s_hat_moisture": float(s_hat_m), "s_hat_ec": float(s_hat_ec),
            "vision_evidence": float(vision_evidence),
        }
