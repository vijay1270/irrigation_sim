"""Frozen FP32 model inference. Positional paths and labels are specified by a CSV."""
import argparse,collections,io,pickle,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from numpy.lib.stride_tricks import sliding_window_view

def load_weights(path):
    with zipfile.ZipFile(path) as archive:
        prefix=archive.namelist()[0].split('/')[0]
        class Reader(pickle.Unpickler):
            def persistent_load(self,obj):
                return np.frombuffer(archive.read(f'{prefix}/data/{obj[2]}'),dtype='<f4')
            def find_class(self,module,name):
                def rebuild(data,offset,shape,strides,*unused):
                    return np.lib.stride_tricks.as_strided(data[offset:],shape=shape,strides=tuple(4*s for s in strides))
                return {('collections','OrderedDict'):collections.OrderedDict,('torch','FloatStorage'):np.float32,('torch._utils','_rebuild_tensor_v2'):rebuild}[(module,name)]
        return Reader(io.BytesIO(archive.read(prefix+'/data.pkl'))).load()['state_dict']

def predict(files,w):
    return forward(np.stack([np.asarray(Image.open(p).convert("RGB").resize((96,96)),dtype=np.float32)/255 for p in files]),w)

def forward(x,w):
    def patches(a):
        a=np.pad(a,((0,0),(1,1),(1,1),(0,0)))
        return sliding_window_view(a,(3,3),axis=(1,2))[:,::2,::2]
    x=np.einsum('bhwcij,ocij->bhwo',patches(x),w['conv1.weight'],optimize=True)+w['conv1.bias']
    x=x.clip(0,6)
    for k in ['dw1','dw2','dw3']:
        x=np.einsum('bhwcij,cij->bhwc',patches(x),w[k+'.depthwise.weight'][:,0])+w[k+'.depthwise.bias']
        x=(x@w[k+'.pointwise.weight'][:,:,0,0].T+w[k+'.pointwise.bias']).clip(0,6)
    return x.mean(axis=(1,2))@w['fc.weight'].T+w['fc.bias']

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('checkpoint');p.add_argument('manifest');p.add_argument('output');a=p.parse_args()
    df=pd.read_csv(a.manifest);w=load_weights(a.checkpoint)
    logits=np.vstack([predict(df.file.iloc[i:i+16],w) for i in range(0,len(df),16)])
    df[['healthy_logit','water_logit','biotic_logit']]=logits
    df['prediction']=np.array(['healthy','water_stressed','other_stress'])[logits.argmax(1)]
    print(pd.crosstab(df.label,df.prediction));df.to_csv(a.output,index=False)
