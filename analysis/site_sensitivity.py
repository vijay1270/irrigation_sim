"""Change one drift setting at a time on the matched station windows."""
from pathlib import Path
import sys
from functools import partial
from unittest.mock import patch
import pandas as pd
import numpy as np
from station_replay import run_station
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent))
from sensors import detect
original=detect.detect_drift
def setting(x,y,z,**kwargs):
    return original(x,y,z,persistence_hours=dwell,residual_threshold=threshold)
data=base/'data'
rows=[]
for threshold,dwell in [(1.2,2),(1.6,2),(2.0,2),(1.6,1),(1.6,3)]:
    with patch.object(detect,'detect_drift',setting):
        for site, target, aux in [('NE_Lincoln_8_ENE',30,31),('NE_Lincoln_11_SW',28,29),('IL_Champaign_9_SW',28,29)]:
            for row in run_station(data/f'CRNH0203-2024-{site}.txt',target,aux):
                rows.append(dict(row,threshold=threshold,dwell=dwell))
df=pd.DataFrame(rows)
df.to_csv(data/'site_sensitivity.csv',index=False)
for key,group in df.groupby(['threshold','dwell','rate']):
    print(key, np.round([100*group['flags'].sum()/group.n.sum(),np.sqrt(group.squared_corrected.sum()/group.n.sum())],3))
