"""
fusion/controller_baselines.py

Three comparison baselines:
 - Fixed-timer: irrigates on a fixed schedule regardless of sensor readings.
 - Single-sensor threshold: irrigates whenever the (possibly faulty) raw
   moisture reading drops below a threshold -- trusts the raw sensor blindly.
 - Threshold + redundant sensors: averages multiple raw sensor channels
   (unweighted -- i.e. NOT reliability-weighted) and thresholds on the mean.
"""
import numpy as np


def fixed_timer_controller(t_hours, interval_hours=24.0, duration_minutes=12.0):
    events = []
    t = interval_hours
    while t <= t_hours[-1]:
        events.append(t)
        t += interval_hours
    return events, duration_minutes


def single_sensor_threshold_controller(t_hours, raw_moisture, threshold=34.0,
                                        cooldown_hours=4.0, duration_minutes=12.0):
    events = []
    t_last = -1e9
    for t, m in zip(t_hours, raw_moisture):
        if np.isnan(m):
            continue  # naive controller: if sensor reports nothing, it does nothing
        if m < threshold and (t - t_last) >= cooldown_hours:
            events.append(t)
            t_last = t
    return events, duration_minutes


def redundant_unweighted_controller(t_hours, raw_channel_list, threshold=34.0,
                                     cooldown_hours=4.0, duration_minutes=12.0):
    """Simple (unweighted) average across redundant raw channels; still
    vulnerable to a stuck-at-high fault dragging the mean upward."""
    stacked = np.vstack(raw_channel_list)
    mean_signal = np.mean(stacked, axis=0)
    events = []
    t_last = -1e9
    for t, m in zip(t_hours, mean_signal):
        if np.isnan(m):
            continue
        if m < threshold and (t - t_last) >= cooldown_hours:
            events.append(t)
            t_last = t
    return events, duration_minutes
