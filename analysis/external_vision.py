"""Evaluate both color-order conventions and retain original treatment IDs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from vision_eval import forward,load_weights
p=argparse.ArgumentParser();p.add_argument('checkpoint');p.add_argument('directory',type=Path);a=p.parse_args()
x=np.load(a.directory/'testData.npy',mmap_mode='r');y=np.load(a.directory/'testLabel.npy')
assert x.shape==(len(y),48,48,3)
w=load_weights(a.checkpoint);out=pd.DataFrame({'sample':np.arange(len(y)),'source_label':y})
for order in ('rgb','bgr'):
    pred=[]
    for batch in range(0,len(y),32):
        imgs=x[batch:batch+32]
        if order=='bgr': imgs=imgs[...,::-1]
        inp=np.stack([np.asarray(Image.fromarray(np.clip(np.rint(im),0,255).astype(np.uint8)).resize((96,96)),dtype=np.float32)/255 for im in imgs])
        pred.extend(forward(inp,w).argmax(axis=1))
    out[order]=pred
    print(order,pd.crosstab(out.source_label,pred),flush=True)
out.to_csv(Path(__file__).parent/'data'/'external_predictions.csv',index=False)
