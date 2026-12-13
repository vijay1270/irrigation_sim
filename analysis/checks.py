from pathlib import Path
import sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from scipy.special import softmax
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from sensors.generate import generate_trace
from sensors.faults import apply_fault
from sensors.calibrate import VirtualEstimator
from sensors.detect import detect_drift
d=here/'data'
df=generate_trace(duration_hours=96,dt_minutes=5,seed=1)
t=df.t_hours.values
gt=df.moisture_gt.values
x=[df[k].values for k in ['temp_raw','humidity_raw','ec_raw']]
m=VirtualEstimator(1.,72)
m.fit(t[:576],[c[:576] for c in x],gt[:576])
for rate in [.15,.35]:
    raw,mask=apply_fault(df.moisture_raw.values.copy(),t,'drift',48.,rate_per_hour=rate)
    f=detect_drift(raw,t,5,persistence_hours=2.)
    onset=t[f & (t>=48)][0]
    flag=t>=onset
    pred=m.predict_sequence_causal(t,x,raw,flag)
    out=np.where(flag,pred,raw)
    print('ramp / onset',rate,onset)
    for w in [flag,mask]:
        print('rmses',*[np.sqrt(np.mean((z[w]-gt[w])**2)) for z in [raw,out]])
    pd.DataFrame(dict(time=t,truth=gt,raw=raw,corrected=out,flag=flag)).to_csv(d/f'ramp{rate}.csv',index=False)
a=pd.read_csv(here.parent/'outputs'/'closed_loop_runs.csv').pivot(index='seed',columns='controller',values='water_L_m2')
diff=a.Proposed-a['Sensor + vision']
print('mean, median, higher, lower', diff.mean(),diff.median(),(diff>0).sum(),(diff<0).sum())
print(diff.groupby(pd.read_csv(here.parent/'outputs'/'closed_loop_runs.csv').groupby('seed').fault_type.first()).mean())
print('diff',diff.mean(),wilcoxon(diff),np.quantile(np.random.default_rng(1917).choice(diff,size=(100000,20)).mean(1),[.025,.975]))
a=pd.read_csv(d/'internal_predictions.csv')
z=a[['healthy_logit','water_logit','biotic_logit']].values
y=a.label.map({'healthy':0,'water_stressed':1,'other_stress':2}).values
for temp in [1,.6226762447462821]:
    p=softmax(z/temp,axis=1)
    correct=p.argmax(1)==y
    c=p.max(1)
    bins=np.minimum((10*c).astype(int),9)
    print('T, accuracy, ECE, Brier',temp,correct.mean(),sum(abs((c-correct)[bins==i].sum()) for i in range(10))/len(y),((p-np.eye(3)[y])**2).sum(1).mean())
    print('healthy errors',p[(y==0)&~correct,1].mean())
    for v in [.4,.7,.8,.9]:
        print('threshold',v,'healthy and stressed hits',*[sum((y==k)&(p.argmax(1)==1)&(p[:,1]>v)) for k in [0,1]])
b=pd.read_csv(d/'external_predictions.csv')
print(pd.crosstab(b.source_label,b.rgb),b.bgr.value_counts())
print(pd.read_csv(here.parent/'outputs'/'table_ablation_runs.csv').groupby('variant').min_moisture.agg(['mean','std']))
