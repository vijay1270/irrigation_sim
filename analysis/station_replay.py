"""Run paired drift injections on nonoverlapping, quality-filtered station records."""
from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd

def run_station(path, target, aux):
    from sensors.calibrate import VirtualEstimator
    from sensors.detect import detect_drift
    df=pd.read_csv(path,sep=r'\s+',header=None)
    dt=pd.to_datetime(df[1].astype(str)+df[2].astype(str).str.zfill(4),format='%Y%m%d%H%M')
    df.index=dt
    rows=[]
    for start in pd.date_range('2024-05-01','2024-08-28',freq='96h'):
        g=df.reindex(pd.date_range(start,periods=96,freq='h'))
        if not ((g[target].between(0,0.6)) & g[aux].between(0,0.6) & g[8].between(-80,60) & g[26].between(0,100) & (g[27]==0)).all():continue
        y=g[target].to_numpy()*100
        x=[g[8].to_numpy(),g[26].to_numpy(),100*g[aux].to_numpy()]
        t=np.arange(96,dtype=float)
        model=VirtualEstimator(alpha=1.0,trailing_window=6)
        model.fit(t[:48],[a[:48] for a in x],y[:48])
        for rate in (0.0,0.15,0.35):
            raw=y+rate*np.maximum(t-48,0)
            flags=detect_drift(raw,t,60,persistence_hours=2.0)
            pred=model.predict_sequence_causal(t[48:],[a[48:] for a in x],raw[48:],flags[48:],initial_history=y[:48])
            corrected=np.where(flags[48:],pred,raw[48:])
            rows.append(dict(station=path.stem,start=str(start.date()),rate=rate,flags=int(flags[48:].sum()),
                             squared_raw=np.sum((raw[48:]-y[48:])**2),squared_corrected=np.sum((corrected-y[48:])**2),n=48))
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('repository',type=Path);p.add_argument('directory',type=Path);a=p.parse_args()
    sys.path.insert(0,str(a.repository.resolve()))
    rows=[]
    for site, target, aux in [('NE_Lincoln_8_ENE',30,31),('NE_Lincoln_11_SW',28,29),('IL_Champaign_9_SW',28,29)]:
        rows.extend(run_station(a.directory/f'CRNH0203-2024-{site}.txt',target,aux))
    res=pd.DataFrame(rows);res.to_csv(Path(__file__).parent/'data'/'station_replay.csv',index=False)
    print(res.groupby(['station','rate']).size())
    for k,g in res.groupby('rate'):
        print(k,len(g),g['flags'].sum()/g.n.sum(),np.sqrt(g.squared_raw.sum()/g.n.sum()),np.sqrt(g.squared_corrected.sum()/g.n.sum()))
