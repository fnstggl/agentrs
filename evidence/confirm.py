"""Read-only analysis of the third-vocabulary predictions."""
import json
import time
import torch
import numpy as np
from torch import nn
from integrate import train,load,loss,Mixer,combine
from summarize import paired


def linear(d,seed):
    # Shared multinomial stacking with learned calibration. Same inputs
    # (including position, set mean and maximum), batches and update count.
    torch.manual_seed(seed)
    net=Mixer()
    rng=torch.get_rng_state()
    net.local=nn.Identity()
    net.final=nn.Linear(63,2)
    torch.set_rng_state(rng)
    opt=torch.optim.AdamW(net.parameters(),lr=.03)
    for j in range(300):
        a=str(j%2)
        i=torch.randint(480,(48,))
        t=torch.randint(4,(48,))
        q=torch.randint(128,(24,))
        x,p,y=d['x'+a][i,t],d['p'+a][i,t][:,:,q].float(),d['y'+a][i,t][:,q]
        obj=loss(combine(p,net(x)),y).mean()
        opt.zero_grad()
        obj.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
    return net.eval()


@torch.no_grad()
def run(d,net,base,few):
    results={}
    for a in '01':
        x,p,y=[d[k+a].flatten(0,1) for k in ('x','p','y')]
        p=p.float()
        def add(k,lp):
            results.setdefault(k,[]).append(loss(lp,y).reshape(-1,5,4)[:,:4].double().numpy())
        def swap(u):
            return u.view(-1,5,4,u.size(1))[:,[3,2,1,0,4]].reshape_as(u)
        w,t=net(x)
        add('soft',combine(p,(w,t)))
        add('swapped',combine(p,(swap(w),swap(t))))
        add('linear',combine(p,base(x)))
        add('four',combine(p,few(x)))
        j=w.argmax(1)
        add('hard',(p[torch.arange(len(j)),j]*t.gather(1,j[:,None])[:,:,None]).log_softmax(-1))
        for beta in [0,4,16,64]:
            add('cv'+str(beta),combine(p,((beta*x[:,:,0]).log_softmax(1),torch.ones_like(w))))
    return {k:np.mean(v,0) for k,v in results.items()}


def summary(z):
    grouped={k:v[:,:,-1].mean(1) for k,v in z.items()}
    return dict(curves={k:v.mean((0,1)).round(6).tolist() for k,v in z.items()},
                by_kind={k:v[:,:,-1].mean(0).round(6).tolist() for k,v in z.items()},
                gain={k:paired(v-grouped['soft']) for k,v in grouped.items()},
                columns=list(z),donors=np.stack(list(grouped.values()),1).round(7).tolist())


def evaluate():
    d,test=load('mix_train.npz'),load('third.npz')
    assert int(test['seed'])==937001 and len(test['p0'])==96*5
    runs={}
    start=time.process_time()
    for seed in [26,27,28]:
        runs[seed]=run(test,train(d,96,seed),linear(d,seed),train(d,4,seed))
    avg=summary({k:np.mean([v[k] for v in runs.values()],0) for k in runs[26]})
    return dict(training_evaluation_cpu_s=time.process_time()-start,practice_cache_s=float(d['cpu_s']),
                test_cache_s=float(test['cpu_s']),labels=[8,12,20,32],
                kinds=['unchanged','A','B','new readout'],mean=avg,
                each={s:summary(z) for s,z in runs.items()})


if __name__=='__main__':
    print(json.dumps(evaluate(),separators=(',',':'),allow_nan=False))
