"""Cross-domain challenge without continuous tables or supplied slots.
The learner sees only switches and outcomes. All labels are noiseless.
The held-out settings are disjoint from all permitted interventions.
"""
import argparse
import time
import json
import numpy as np
import torch
import replay as r
from integrate import train,load
from summarize import paired
from swm2.v3gpu import switches as SW

KINDS=['parity','multiplex','random_table','wide_parity']


def environment(seed,kind):
    rng=np.random.default_rng([seed,891])
    x=torch.tensor((np.arange(1024)[:,None]>>np.arange(10))%2)
    z=x[:,rng.permutation(10)]
    if kind=='multiplex':
        y=torch.where(z[:,0]>0,z[:,1],z[:,2])
    elif kind=='random_table':
        table=torch.tensor(rng.integers(0,2,16))
        y=table[z[:,:4]@torch.tensor([1,2,4,8])]
    else:
        y=z[:,:5 if kind=='wide_parity' else 3].sum(1)%2
    y=(y+int(rng.integers(2)))%2
    idx=rng.permutation(1024)
    train,pool,ask=idx[:8],idx[8:136],idx[136:392]
    return SW.Host(x[train],y[train],x[pool],y[pool],x[ask]),y[ask]


def loss(pred,y):
    return float(-pred.gather(1,y[:,None]).mean())


def baseline(env):
    return SW.RT.SO.solve(env.x[None].float(),env.ask[None].float(),env.y[None],
                    torch.ones(1,len(env.y),dtype=torch.bool),torch.tensor([[1,1,0,0]],dtype=torch.bool))[1][0,:,:2]


@torch.no_grad()
def one(seed,kind,model,limit):
    out={}
    for policy in ('passive','entropy','information'):
        env,y=environment(seed,kind)
        art,tr,s=r.E.research_episode(None,env,limit,None,policy=policy)
        assert len(env.y)==8+limit and len(set(t[0] for t in tr))==limit
        pred=lambda a:r.E.deploy(a,env,None,None,None)
        out[policy]=loss(pred(art),y)
        if policy=='information':
            # Exchange the graph generator only and retain the actual rows.
            for key,agent in [('single','single'),('jackknife','jackknife'),('transfer',model)]:
                a=SW.build(art.edges,env.x,env.y,agent)
                out[key]=loss(pred(a),y)
            out['kernel']=loss(baseline(env),y)
            short=art.edges[(art.edges!=0).sum(1)<=2]
            out['max_two']=loss(pred(SW.build(short,env.x,env.y,None)),y)
            wide=SW.language(10,5)
            out['max_five']=loss(pred(SW.build(wide,env.x,env.y,None)),y)
    return out


def run(n,seed):
    start=time.process_time()
    model=train(load('mix_train.npz'),96)
    trained=time.process_time()-start
    collected=[]
    for j in range(n):
        collected.append([[one(seed+j,k,model,l) for l in (0,4,12,24)] for k in KINDS])
    keys=list(collected[0][0][0])
    vals=np.array([[[list(e.values()) for e in c] for c in b] for b in collected])
    assert np.isfinite(vals).all()
    gains=vals[:,:,-1]-vals[:,:,-1,keys.index('information'),None]
    return dict(seed=seed,n=n,training_cpu_s=trained,total_cpu_s=time.process_time()-start,
        labels=[8,12,20,32],columns=keys,kinds=KINDS,
        curves={k:vals[:,:,:,j].mean(0).round(6).tolist() for j,k in enumerate(keys)},
        gain32={k:[paired(gains[:,a,j]) for a in range(len(KINDS))] for j,k in enumerate(keys)},
        rows_at32=vals[:,:,-1].round(6).tolist())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('n',type=int)
    p.add_argument('seed',type=int)
    a=p.parse_args()
    print(json.dumps(run(a.n,a.seed),separators=(',',':'),allow_nan=False))
