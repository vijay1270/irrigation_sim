"""Physics-informed causal soil-moisture state observer for closed-loop control."""
from __future__ import annotations
import math


def et_proxy(temp_c: float, humidity_pct: float, hour: float) -> float:
    """Simple bounded ET proxy in %VWC/hour using weather available at the edge."""
    daytime = max(0.0, math.sin(2 * math.pi * ((hour % 24.0) - 6.0) / 24.0))
    heat = max(0.7, 1.0 + 0.02 * (float(temp_c) - 27.0))
    dryness = max(0.5, 1.0 + 0.8 * (1.0 - float(humidity_pct) / 100.0))
    return max(0.03, (0.08 + 0.16 * daytime) * heat * dryness)


class SoilMoistureObserver:
    """One-state process observer with measurement correction.

    The observer predicts natural dry-down/rain recharge and gently corrects
    toward healthy measurements. When the sensor is flagged, no faulty value
    is used; the prediction continues recursively.
    """
    def __init__(self, initial_moisture=42.0, gain=0.25, rain_gain=0.12,
                 drainage=0.18, field_capacity=50.0, lower_bound=8.0, upper_bound=55.0):
        self.state = float(initial_moisture)
        self.gain = gain
        self.rain_gain = rain_gain
        self.drainage = drainage
        self.field_capacity = field_capacity
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound

    def predict(self, temp_c, humidity_pct, hour, rain_mm=0.0, dt_h=0.25):
        self.state -= et_proxy(temp_c, humidity_pct, hour) * dt_h
        self.state += float(rain_mm) * dt_h * self.rain_gain
        if self.state > self.field_capacity:
            self.state -= self.drainage * (self.state - self.field_capacity)
        self.state = min(self.upper_bound, max(self.lower_bound, self.state))
        return self.state

    def update(self, measurement=None, flagged=False):
        if measurement is not None and not flagged and math.isfinite(float(measurement)):
            self.state += self.gain * (float(measurement) - self.state)
            self.state = min(self.upper_bound, max(self.lower_bound, self.state))
        return self.state
    def apply_irrigation(self, duration_minutes, refill_per_min=0.42, efficiency=0.82):
        self.state += float(duration_minutes) * refill_per_min * efficiency
        self.state = min(self.upper_bound, max(self.lower_bound, self.state))
        return self.state

