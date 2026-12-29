"""Full research_episode -> paid interaction -> Program -> fresh deployment."""
import argparse
import time
import json
import numpy as np
import torch
from panels import r,P,groups,AdaptiveMemory,history,KINDS
from policy import train, PRICE
from summarize import paired


def make(g,R,device='cpu'):
    # The same recipients on two opposite sets of questions. Inputs and
    # all answers available to purchase are identical in these two forks.
    ix=torch.arange(len(R),device=device).repeat(2)
    b=r.bench(g,R,ix)
    m=len(ix)//2
    b.asked=torch.cat([b.asked[:m,:128],b.asked[m:,128:]],0)
    assert (b.outside(b.asked).float().mean(1)==torch.arange(2).repeat_interleave(m)).all()
    return P.Study(b)


@torch.no_grad()
def play(agent,mem,g,R,y,policy,budget=6):
    env=make(g,R)
    ask=torch.cat((y[:,:128],y[:,128:]),0)
    start=time.process_time()
    art,trace,s=r.E.research_episode(agent,env,budget,None,policy=policy,memory=mem)
    loss=r.E.deploy(art,env,None,None,ask).mean(1)
    cost=time.process_time()-start
    assert torch.equal(s.count,env.actions) and torch.equal(s.on,env._on)
    assert (env._on.sum(1)==8+4*env.actions.sum(1)).all()
    assert torch.isfinite(loss).all() and (env.actions.sum(1)<=budget).all()
    a=trace[0]['action'] if trace else torch.full_like(s.b.k,-1)
    lots=env.actions.sum(1)
    result=torch.stack([loss,loss+lots*PRICE,lots,env.actions[:,1],a,art.mode],1)
    return result.reshape(2,-1,5,6).permute(1,0,2,3).numpy(),cost


def analyze(parts):
    data={key:np.concatenate([p[key][0] for p in parts]) for key in parts[0]}
    n=len(parts)
    out={}
    for k,v in data.items():
        a=v[...,4]
        out[k]=dict(means=v.mean((0,1,2))[:4].round(6).tolist(),
                    by_region=v.mean((0,2))[:,:4].round(6).tolist(),
                    by_kind=v.mean((0,1))[:,0].round(6).tolist(),
                    correct_pair=float(((a[:,0]==0)&(a[:,1]==1)).mean()),
                    stop_first=float((a==-1).mean()),
                    cpu_s=round(sum(t[k][1] for t in parts),4))
    rec=lambda k:data[k][...,1].mean((1,2))
    delta={k+' minus live':paired(rec(k)-rec('live')) for k in data if k!='live'}
    return dict(metrics=['loss','loss plus .01/lot','lots','outside lots'],kinds=KINDS,arms=out,
                paired_95=delta,columns=list(data),group_priced=np.stack([rec(k) for k in data],1).round(6).tolist())


def study(log,seed,n,novel,init=211):
    start=time.process_time()
    mem=AdaptiveMemory().fit(history())
    full=train(log,init)
    blind=train(log,init,blind=True,reader=full.reader)
    training=time.process_time()-start
    parts=[]
    for j in range(0,n,4):
        g,R,y=groups(seed+j//4,min(n-j,4),novel)
        p={}
        for policy in ['live','blind','cross','overlap','fixed','pool','cv','stop']:
            p[policy]=play(blind if policy=='blind' else full,mem,g,R,y,policy)
        parts.append(p)
        print(j,time.process_time()-start,flush=True)
    return dict(seed=seed,groups=n,novel=novel,training_seed=init,practice_cpu_s=float(log['cpu_s']),
                training_cpu_s=training,study_cpu_s=time.process_time()-start,**analyze(parts))


if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('log')
    q.add_argument('out')
    q.add_argument('seed',type=int)
    q.add_argument('groups',type=int)
    q.add_argument('--novel',action='store_true')
    q.add_argument('--init',type=int,default=211)
    a=q.parse_args()
    o=study(np.load(a.log),a.seed,a.groups,a.novel,a.init)
    with open(a.out,'w') as f:
        json.dump(o,f,separators=(',',':'),allow_nan=False)
        f.write('\n')
