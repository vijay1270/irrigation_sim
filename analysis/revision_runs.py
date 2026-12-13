"""Reproduce the revision's matched simulations with the pinned irrigation_sim source."""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from functools import partial
import pandas as pd
import numpy as np
from unittest.mock import patch

FAULTS = ["stuck_at_high", "drift", "elevated_noise", "spike", "stuck_at_low"]
SETTINGS = {
    "default": {}, "no_substitution": {"reliability":False},
    "alpha_low":{"alpha":0.8}, "alpha_high":{"alpha":1.2},
    "beta_low":{"beta":0.30}, "beta_high":{"beta":0.60},
    "gamma_low":{"gamma":0.15}, "gamma_high":{"gamma":0.45},
    "theta_low":{"theta_on":0.12}, "theta_high":{"theta_on":0.24},
    "dwell_low":{"persistence_hours":1}, "dwell_high":{"persistence_hours":3},
    "residual_low":{"residual_threshold":1.5}, "residual_high":{"residual_threshold":2.5},
}

def run(pair):
    from experiments import run_closed_loop_experiment as sim
    from fusion.algorithm1 import FusionParams
    from sensors.online import OnlineSensorHealthMonitor
    name, seed = pair
    settings=SETTINGS[name].copy()
    reliability=settings.pop("reliability",True)
    monitor={k:settings.pop(k) for k in ("persistence_hours","residual_threshold") if k in settings}
    fault=FAULTS[seed % len(FAULTS)]
    with patch.object(sim, "FusionParams", partial(FusionParams, **settings)), patch.object(sim, "OnlineSensorHealthMonitor", partial(OnlineSensorHealthMonitor, **monitor)):
        r=sim._run_controller(seed, "Proposed", duration_weeks=2, fault_type=fault, severity=1.25, reliability_enabled=reliability)
    return dict(setting=name,seed=seed,fault=fault,water=r["water_L_m2"],stress=r["stress_hours_pct"],minimum=r["min_moisture"],coverage=r["fault_detected_pct"],nominal_flags=100*r["flags"][~r["fault_mask"]].mean())

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("repository",type=Path);p.add_argument("--workers",type=int,default=4)
    a=p.parse_args();sys.path.insert(0,str(a.repository.resolve()))
    out=Path(__file__).resolve().parent/'data'
    out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        df=pd.DataFrame(pool.map(run,[(p,s) for p in SETTINGS for s in range(10)]))
    df.to_csv(out/"matched_runs.csv",index=False)
    print(df.groupby("setting").mean(numeric_only=True).round(3).to_string())
