"""Exploratory, match the proportion of histories across practice sizes.
Use nested subsets with different random block orders across starts. The
same final candidate solver, paid budget and 300 updates in every fit."""
import time
import json
import numpy as np
import torch
from integrate import train,load,loss,combine
from summarize import paired


def order(tr,seed):
    rng=np.random.default_rng(seed+120)
    blocks=np.stack([2*rng.permutation(12),2*rng.permutation(12)+1],1).ravel()
    idx=(blocks[:,None]*20+np.arange(20)).ravel()
    return {k:v[idx] if v.ndim else v for k,v in tr.items()}


@torch.no_grad()
def calc(model,d):
    vals=[]
    for a in '01':
        x,p,y=[d[k+a].flatten(0,1) for k in ('x','p','y')]
        w,t=model(x)
        crossed=w.view(-1,5,4,w.size(1))[:,[3,2,1,0,4]].reshape_as(w)
        def grade(z):
            return loss(combine(p.float(),(z,t)),y).reshape(-1,5,4)[:,:4].double().numpy()
        vals.append(np.stack([grade(w),grade(crossed)]))
    return np.mean(vals,0)


def evaluate():
    tr,te=load('mix_train.npz'),load('third.npz')
    start=time.process_time()
    tests={}
    for seed in (26,27,28):
        d=order(tr,seed)
        for k in [8,24,48,96]:
            tests.setdefault(str(k),[]).append(calc(train(d,k,seed),te))
        tests.setdefault('96_no_temperature',[]).append(calc(train(d,96,seed,calibrate=False),te))
    z={k:np.mean(v,0) for k,v in tests.items()}
    gain={k:(v[0]-z['96'][0]).mean(1) for k,v in z.items()}
    rows={k:v[0].mean(1) for k,v in z.items()}
    return dict(seeds=[26,27,28],cpu_s=time.process_time()-start,
            curves={k:v.mean(0).round(6).tolist() for k,v in rows.items()},
            gains_at32={k:paired(v[:,-1]) for k,v in gain.items()},
            additional_learning={k:paired(v[:,-1]-v[:,0]) for k,v in gain.items()},
            cost_of_crossing_weights_twins={k:paired((v[1]-v[0])[:,1:3,-1].mean(1)) for k,v in z.items()},
            columns=list(rows),donor_losses_at_8_and_32=np.stack([v[:,[0,3]] for v in rows.values()],1).round(7).tolist())


if __name__=='__main__':
    print(json.dumps(evaluate(),separators=(',',':'),allow_nan=False))
