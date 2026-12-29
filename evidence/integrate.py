"""Matched candidate comparisons with priors fitted on separate practice."""
import argparse
import json
import time
import numpy as np
import torch
from panels import KINDS
from swm2.v3gpu.integrate import Mixer,combine
from compare_routes import load
from summarize import paired


def loss(lp,y):
    return -lp.gather(-1,y.long()[...,None]).squeeze(-1).clamp_min(np.log(1e-4)).mean(-1)


def train(d,n,seed=26,blind=False,calibrate=True,steps=300):
    torch.manual_seed(seed)
    net=Mixer(blind,calibrate)
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    for j in range(steps):
        a=str(j%2)
        i=torch.randint(n*5,(48,))
        t=torch.randint(4,(48,))
        q=torch.randint(128,(24,))
        x,p,y=d['x'+a][i,t],d['p'+a][i,t][:,:,q].float(),d['y'+a][i,t][:,q]
        pred=combine(p,net(x))
        obj=loss(pred,y).mean()
        opt.zero_grad()
        obj.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
    return net.eval()


@torch.no_grad()
def assess(d,nets):
    both={}
    for a in ('0','1'):
        x,p,y=(d[k+a].flatten(0,1) for k in ('x','p','y'))
        p=p.float()
        one=lambda pred:loss(pred,y).reshape(-1,4)
        add=lambda k,v:both.setdefault(k,[]).append(one(v))
        sel=lambda i:p[torch.arange(len(x)),i]
        z=x[:,:,0]
        for k in range(5):
            add(['keep','edit','compose','raw','split'][k],p[:,k])
        add('cv',sel(z.argmax(-1)))
        for temp in (0,4,16,64):
            add('loo_mix_'+str(temp),combine(p,((temp*z).log_softmax(1),torch.ones_like(z))))
        for name,net in nets.items():
            w,t=net(x)
            add(name,combine(p,(w,t)))
            if name=='soft':
                add('argmax',sel(w.argmax(1)).mul(t.gather(1,w.argmax(1)[:,None])[:,:,None]).log_softmax(-1))
                # Swap mixture coefficients only. Keep every candidate
                # and all fitted readouts identical in the recipient.
                swap=lambda y:y.view(-1,5,4,y.shape[-1])[:,[3,2,1,4,0]].reshape_as(y)
                add('cross',combine(p,(swap(w),swap(t))))
    L={k:torch.stack(v).mean(0).numpy().astype(float) for k,v in both.items()}
    report=lambda v:v.mean(0).round(6).tolist()
    group=lambda v:v[:,-1].reshape(-1,5)
    return dict(curves={k:report(v) for k,v in L.items()},
                kinds={k:report(group(v)) for k,v in L.items()},
                gains={k:paired(group(v-L['soft']).mean(1)) for k,v in L.items()},
                gains_excluding_unrelated={k:paired(group(v-L['soft'])[:,:4].mean(1)) for k,v in L.items()},
                columns=list(L),rows=np.stack([group(v).mean(1) for v in L.values()],1).round(6).tolist())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('train')
    p.add_argument('challenge',nargs='+')
    a=p.parse_args()
    tr=load(a.train)
    n=len(tr['x0'])//5
    tic=time.process_time()
    nets=dict(soft=train(tr,n),prior=train(tr,n,blind=True),
              uncalibrated=train(tr,n,calibrate=False),
              four=train(tr,4),sixteen=train(tr,16))
    out=dict(training_cpu_s=time.process_time()-tic,practice_cpu_s=float(tr['cpu_s']),
             training_groups=n,seed=int(tr['seed']),kinds=KINDS,labels=[8,12,20,32])
    for path in a.challenge:
        d=load(path)
        out[path]=dict(seed=int(d['seed']),collection_cpu_s=float(d['cpu_s']),**assess(d,nets))
    print(json.dumps(out,separators=(',',':'),allow_nan=False))
