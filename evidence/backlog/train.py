"""Atomic blocks. Only digests, forecasts, accounting and decisions are public."""
from pathlib import Path
import gzip
import json
import sys
import numpy as np
from . import proposals,learn
from .records import (CACHE,canonical,commit_once,digest,measure,pack,path,require)

SNAPS=(0,1,10,100)
SHAPE=(len(learn.MODES),3,38,learn.WIDTH)
ROOT=CACHE/'practice'


def start(group):
    state=np.zeros(SHAPE,dtype='<f8')
    state[:,0]=learn.initial(group)
    return state


def load(group,n=100,root=ROOT):
    if not n:
        return start(group)
    return np.frombuffer((root/str(group)/f'{n-1}.state').read_bytes(),
                         dtype='<f8').reshape(SHAPE).copy()


def advance(group,j,values,first,z,y):
    report={}
    for i,m in enumerate(learn.MODES):
        before=digest(values[i,0].tobytes())
        pred=learn.predict(values[i,0],z,m=='blind')
        ids=pred.argmax(axis=1)
        a,c=learn.prepare(group,j,m,z,y,first)
        error=learn.update(values[i],j,a,c)
        report[m]=dict(before=before,after=digest(values[i,0].tobytes()),loss=error,
                  forecast=digest(pred.tobytes()),chosen=ids.tolist(),
                  observed=y[np.arange(len(y)),ids].tolist(),
                  mean=float(y.mean()),max_mean=float(y.max(1).mean()),
                  held_mse=float(np.mean((pred-learn.center(y))**2)))
    return report


def train(group,blocks=100,root=ROOT):
    folder=root/str(group)
    folder.mkdir(parents=True,exist_ok=True)
    logs=[]
    state=start(group)
    first=None
    for j in range(blocks):
        saved=folder/f'{j}.state'
        note=folder/f'{j}.json'
        old=digest(state.tobytes())
        if note.exists():
            item=json.loads(note.read_bytes())
            state=load(group,j+1,root)
            if not j:
                raw=np.frombuffer((folder/'first.bin').read_bytes(),dtype='<f8').reshape(100,6,19)
                first=raw[:,:,:18].copy(),raw[:,:,18].copy()
                require(digest(raw.tobytes())==item['experience'],'repeat data')
        else:
            # Save paid outcomes separately from mutable optimizer state.
            shared=folder/('first.bin' if not j else f'{j}.bin')
            acquired=folder/f'{j}.data'
            if acquired.exists():
                info=json.loads(acquired.read_bytes())
                raw=np.frombuffer(shared.read_bytes(),dtype='<f8').reshape(100,6,19)
                require(digest(raw.tobytes())==info['data'],'inputs')
                z,y=raw[:,:,:18].copy(),raw[:,:,18].copy()
            else:
                z,y,info=proposals.batch(group,j)
                data=np.concatenate([z,y[:,:,None]],axis=2).astype('<f8').tobytes()
                info['data']=digest(data)
                if shared.exists():
                    require(shared.read_bytes()==data,'existing rollout')
                else:
                    commit_once(shared,data)
                commit_once(acquired,canonical(info))
            if not j:
                first=z,y
            report,cost=measure(advance,group,j,state,first,z,y)
            item=dict(stats=info,update=cost,report=report,old=old,new=digest(state.tobytes()),
                      experience=info['data'])
            if saved.exists():
                require(saved.read_bytes()==state.tobytes(),'interrupted update')
            else:
                commit_once(saved,state.tobytes())
            commit_once(note,canonical(item))
        require(item['old']==old and item['new']==digest(state.tobytes()) and
                 item['stats']['block']==j,'checkpoint')
        logs.append(item)
    return logs


if __name__=='__main__':
    records=[]
    for g in range(8):
        logs=train(g)
        records.append(dict(history=g,logs=logs))
        print(g,sum(r['stats']['moves'] for r in logs),logs[-1]['new'][:12],flush=True)
    p=path('practice')
    if p.exists():
        require(gzip.decompress(p.read_bytes())==canonical(records),'changed run')
    else:
        commit_once(p,pack(records))
