"""Matched update practice with identical eight-row predictions."""
import time
import json
import torch
import numpy as np
from integrate import load,train,combine,loss
from balanced import order
from swm2.v3gpu.revision import Update,revise
from summarize import paired


@torch.no_grad()
def frozen(net,d):
    return {a:tuple(t.unflatten(0,(-1,4)) for t in net(d['x'+a].flatten(0,1))) for a in '01'}


def fit(data,prior,n,seed,recurrent):
    torch.manual_seed(seed+10)
    model=Update(recurrent)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    for j in range(240):
        a=str(j%2)
        i=torch.randint(n*5,(40,))
        t=torch.randint(1,4,(len(i),))
        q=torch.randint(128,(24,))
        x=data['x'+a][i]
        y=data['y'+a][i,t][:,q]
        p=data['p'+a][i,t][:,:,q].float()
        delta=model(x)[torch.arange(len(i)),t]
        params=revise(tuple(tensor[i,t] for tensor in prior[a]),delta)
        cost=loss(combine(p,params),y).mean()
        opt.zero_grad()
        cost.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    return model.eval()


@torch.no_grad()
def calc(data,prior,models):
    out={}
    for a in '01':
        x,p,y=(data[k+a] for k in ('x','p','y'))
        def grade(change):
            w,t=revise(prior[a],change)
            lp=combine(p.flatten(0,1).float(),(w.flatten(0,1),t.flatten(0,1)))
            return lp,loss(lp,y.flatten(0,1)).reshape(-1,5,4)[:,:4].double().numpy()
        z={k:m(x) for k,m in models.items()}
        z['crossed']=z['96'].unflatten(0,(-1,5))[:,[3,2,1,0,4]].flatten(0,1)
        z['base']=torch.zeros_like(z['96'])
        ref=grade(z['base'])[0][::4]
        for k,change in z.items():
            lp,v=grade(change)
            assert torch.equal(lp[::4],ref)
            out.setdefault(k,[]).append(v)
    return {k:np.mean(v,0) for k,v in out.items()}


def stats(d):
    G={k:v.mean(1) for k,v in d.items()}
    return dict(means={k:v.mean(0).round(7).tolist() for k,v in G.items()},
                gain32={k:paired((v-G['96'])[:,-1]) for k,v in G.items()},
                later={k:paired((v-G['96'])[:,1:].mean(1)) for k,v in G.items()},
                by_kind={k:v[:,:,-1].mean(0).round(7).tolist() for k,v in d.items()},
                columns=list(G),donors=np.stack(list(G.values()),1).round(7).tolist())


def run():
    init,dev,te=[load(name+'.npz') for name in ('mix_train','later','fourth')]
    start=time.process_time()
    runs=[]
    for seed in (26,27,28):
        base=train(init,96,seed).requires_grad_(False)
        tr=order(dev,seed)
        prior=frozen(base,tr)
        models={k:fit(tr,prior,8 if k=='8' else 96,seed,k!='current') for k in ['8','96','current']}
        runs.append(calc(te,frozen(base,te),models))
    s=stats({k:np.mean([v[k] for v in runs],0) for k in runs[0]})
    s['each_start']=[stats(v)['gain32'] for v in runs]
    s['cpu_s']=time.process_time()-start
    s['cache_s']=[float(z['cpu_s']) for z in (init,dev,te)]
    s['initial_equal']=True
    return s


if __name__=='__main__':
    print(json.dumps(run(),separators=(',',':'),allow_nan=False))
