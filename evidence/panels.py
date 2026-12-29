"""Fresh public synthetic challenge sets. No worker packet or reserved seeds."""
import argparse
import time
import numpy as np
import torch
import replay as r
from recover import history, AdaptiveMemory
import gate
from swm2.v3gpu import plastic as P

NEW = (lambda a,b: np.sin(a*b),lambda a,b: np.tanh(3*(a+b))*(a-b),
       lambda a,b: np.exp(-abs(a-2*b)),lambda a,b: np.maximum(np.cos(a),np.sin(3*b)),
       lambda a,b: b/(1+abs(a)),lambda a,b: np.hypot(a+1,b-1),
       lambda a,b: np.sin(2*a)*np.cos(2*b),lambda a,b: np.tanh(a*b*3)+.3*a)
KINDS=('unchanged','A','B','new_readout','unrelated')


def groups(seed,n,novel=False):
    # Gate's fifth receiver duplicates A. Replace that receiver with a
    # genuinely unrelated outside mechanism on the two unused input columns.
    original=gate.B.OPS
    try:
        if novel:
            gate.B.OPS=NEW
        with r.CPU():
            g,R,y=gate.invent(seed,n)
    finally:
        gate.B.OPS=original
    ix=torch.arange(4,n*5,5)
    g['asked'][ix]=g['asked'][ix-1]
    b=r.bench(g,R,ix)
    rng=np.random.default_rng([seed,714])
    for j,i in enumerate(ix.tolist()):
        other=[d for d in range(10) if d not in b.slots[j] and d!=b.column[j] and b.first[j,:,d].abs().sum()>0]
        d=rng.choice(other)
        f=lambda x: torch.bucketize(x[...,d],torch.special.ndtri(torch.arange(1,b.k[j])/b.k[j]))
        y[i]=torch.where(P.outside(b,b.asked)[j],f(b.asked[j]),y[i-1])
        R[i,b.name[j]]=f(b.lots[j,b.name[j]]).numpy()
    g['donor_X']=g['donor_X'][:,:96]
    g['donor_y']=g['donor_y'][:,:96]
    return g,R,y


def score(p,y):
    l=-p.gather(-1,y[...,None]).squeeze(-1).clamp_min(np.log(1e-4))
    return l.reshape(len(l),2,-1).mean(-1)


def one_batch(g,R,y,i,mem):
    b=r.bench(g,R,i)
    env=P.Study(b)
    s=P.Beliefs(env.inputs,mem)
    features,losses,choices=[],[],[]
    for step in range(7):
        graphs=s.graphs()
        features.append(s.features(graphs))
        hs=s.logit
        ml=hs.clone()
        ml[:,0]-=np.log(.4)
        ml[:,1:-1]-=np.log(.4/96)
        ml[:,-1]-=np.log(.2)
        ids=[*r.choose(hs,b.T)[:2],ml.argmax(1)]
        choices.append(torch.stack([torch.where(j==0,0,torch.where(j>96,4,1)) for j in ids],1))
        if step in (0,1,3,6):
            losses.append(torch.stack([score(r.E.deploy(a,env,None,None,None),y[i]) for a in graphs],1))
        if step<6:
            a=torch.ones_like(b.k)
            p=s.forecast()
            x,labels=env.pay(a,6)
            s.observe(a,x,labels,p)
    assert torch.equal(env.actions,s.count)
    return {k:torch.stack(z,1).numpy() for k,z in [('features',features),('losses',losses),('choices',choices)]}


@torch.no_grad()
def collect(seed,n,novel,memories):
    start=time.process_time()
    hist=history()
    memories={k:AdaptiveMemory().fit(hist[:int(k)]) if k!='base' else None for k in memories}
    batches=[]
    for j in range(0,n,4):
        g,R,y=groups(seed+j//4,min(4,n-j),novel)
        part={}
        for name,mem in memories.items():
            for k,x in one_batch(g,R,y,torch.arange(len(y)),mem).items():
                assert np.isfinite(x).all()
                part[name+'_'+k]=x
        batches.append(part)
        print(j,len(y),time.process_time()-start,flush=True)
    return dict(cpu_s=time.process_time()-start,seed=seed,
                **{k:np.concatenate([b[k] for b in batches]) for k in part})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out')
    p.add_argument('seed',type=int)
    p.add_argument('groups',type=int)
    p.add_argument('mem',nargs='+')
    p.add_argument('--novel',action='store_true')
    q=p.parse_args()
    np.savez_compressed(q.out,**collect(q.seed,q.groups,q.novel,q.mem))
