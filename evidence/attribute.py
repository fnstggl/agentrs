"""Exploratory follow-up. Keep each graph fit fixed. Exchange only mixing
weights, only sharpness, or both across different paired changes. Include
a same-size learned gate without access to candidate fit diagnostics."""
import time
import json
import numpy as np
import torch
from integrate import load,train,loss,combine
from summarize import paired


@torch.no_grad()
def one(net,prior,few,data):
    records={}
    for a in '01':
        x,p,y=[data[k+a].flatten(0,1) for k in ('x','p','y')]
        p=p.float()
        w,t=net(x)
        fw,ft=prior(x)
        swap=lambda v:v.view(-1,5,4,v.size(1))[:,[3,2,1,0,4]].reshape_as(v)
        def add(k,b,c):
            records.setdefault(k,[]).append(loss(combine(p,(b,c)),y).reshape(-1,5,4)[:,:4].double().numpy())
        add('full',w,t)
        add('cross_weights',swap(w),t)
        add('cross_temperature',w,swap(t))
        add('fixed_gate',fw,ft)
        add('fixed_gate_weights',fw,t)
        add('fixed_gate_temperature',w,ft)
        add('four',*few(x))
    return {k:np.mean(v,0) for k,v in records.items()}


def report(rows):
    gain={k:v-rows['full'] for k,v in rows.items()}
    return dict(mean={k:v.mean((0,1)).round(7).tolist() for k,v in rows.items()},
        at32={k:paired(v[:,:,-1].mean(1)) for k,v in gain.items()},
        at32_twins={k:paired(v[:,1:3,-1].mean(1)) for k,v in gain.items()},
        at32_new_readout={k:paired(v[:,3,-1]) for k,v in gain.items()},
        additional_8_to_32={k:paired((v[:,:,3]-v[:,:,0]).mean(1)) for k,v in gain.items()},
        columns=list(gain),paired_gain_rows=np.stack([v[:,:,-1].mean(1) for v in gain.values()],1).round(7).tolist())


if __name__=='__main__':
    tic=time.process_time()
    tr,te=load('mix_train.npz'),load('third.npz')
    runs=[one(train(tr,96,i),train(tr,96,i,blind=True),train(tr,4,i),te) for i in (26,27,28)]
    o=report({k:np.mean([r[k] for r in runs],0) for k in runs[0]})
    o['cpu_s']=time.process_time()-tic
    print(json.dumps(o,separators=(',',':'),allow_nan=False))
