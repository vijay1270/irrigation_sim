"""Closed-loop false visual alarm stress test using the bundled simulator."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from experiments import run_closed_loop_experiment as gate_simulation
def trial(args):
    seed,p,gate=args
    kind=['stuck_at_high','stuck_at_low','drift','spike','elevated_noise','complete_failure'][seed%6]
    r=gate_simulation._run_controller(seed,'Proposed',4,kind,1.25,alarm_probability=p,gated=gate)
    return dict(seed=seed,fault=kind,probability=p,gate=gate,water=r['water_L_m2'],stress=r['stress_hours_pct'],minimum=r['min_moisture'],alarm_pulses=r['alarm_pulses'])
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        df=pd.DataFrame(pool.map(trial,[(s,p,g) for s in range(20) for p in (0,.01,.05) for g in (False,True)]))
    df.to_csv(root/'analysis/data/gate.csv',index=False)
    print(df.groupby(['probability','gate']).mean(numeric_only=True).to_string())
