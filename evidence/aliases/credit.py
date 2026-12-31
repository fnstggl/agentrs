"""Measure hypothetical choices from the same paid support. Atomic blocks of 100."""
import sys
from time import process_time,monotonic
from resource import getrusage,RUSAGE_SELF
import torch
import numpy as np
from lab.alias_value import credit
from .train import CACHE,DIR,load,writer,fingerprint
from work.route import atomic,canonical,commit_once,digest,require
from io import BytesIO


def pack(**arrays):
    buf = BytesIO()
    np.savez(buf,**arrays)
    return buf.getvalue()


def collect(label,model):
    base = CACHE/'credit'/label
    base.mkdir(parents=True,exist_ok=True)
    x,y = load(label)
    kept = []
    for i in range(0,len(x),100):
        p = base/f'{i}.npz'
        if not p.exists():
            t,w = process_time(),monotonic()
            k = 4+4*((np.arange(i,i+100)//6)%3)
            data = []
            index = []
            for j in (4,8,12):
                ids = np.flatnonzero(k==j)
                index.extend(ids.tolist())
                data.append(credit(model,x[i+ids],y[i+ids],j))
            v,advantages,pred,reply = [torch.cat(z,0).numpy()[np.argsort(index)] for z in zip(*data)]
            require(v.shape==(100,10,44) and advantages.shape==(100,10,2),'credit')
            atomic(p,pack(v=v,advantages=advantages,k=k,pred=pred,reply=reply,
                          cpu=[process_time()-t],wall=[monotonic()-w]))
        with np.load(p,allow_pickle=False) as d:
            kept.append(dict(d))
    allrows = {h:np.concatenate([v[h] for v in kept]) for h in kept[0]}
    dest = CACHE/'credit'/(label+'.npz')
    commit_once(dest,pack(**allrows))
    out = dict(episodes=len(x),weights=fingerprint(model),
               cpu=float(allrows['cpu'].sum()),wall=float(allrows['wall'].sum()),
               peak=getrusage(RUSAGE_SELF).ru_maxrss,bytes=dest.stat().st_size,
               hashes={k:digest(v.tobytes()) for k,v in allrows.items() if k not in ('cpu','wall')})
    commit_once(DIR/('credit-'+label+'.json'),canonical(out)+b'\n')
    print(label,len(x),out['cpu'],out['bytes'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = writer('true',3000)
    for label in ('practice','practice-check'):
        collect(label,model)
