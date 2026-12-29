"""Search on downstream reward, without target-domain examples in the search."""
import sys
import json
import numpy as np
from duel import fit,observe,compile_graph
from field_train import mutate


def training(z,seed):
    rng=np.random.default_rng(seed)
    tables=[]
    for r in range(30):
        idx=rng.choice(len(z),512,replace=False)
        cut=(16,64,128,256,384)[r%5]
        for goal in ("predict","deploy"):
            m=fit(z[idx[:cut]],goal)
            x,y=observe(z[idx[cut:]],goal)
            # For each first test and outcome, compute the value of every
            # possible second test, with the already fitted terminal action.
            k=x.shape[1]
            t=np.stack([1-x,x],2).reshape(len(x),-1)
            q=(t.T@(t[:,:,None]*y[:,None,:]).reshape(len(x),-1)/len(x)).reshape(k,2,k,2,-1)
            val=np.take_along_axis(q,m["leaf"][...,None],axis=-1)[...,0].sum(3)
            scale=np.maximum(.01,y.max(1).mean()-y.mean(0).max())
            tables.append((m["F"],val/scale,len(x)))
    return np.stack([t[0] for t in tables]),np.stack([t[1] for t in tables]),sum(t[2] for t in tables)


def search(data,seed,blind):
    F,V,rollouts=data
    n,k=V.shape[:2]
    rng=np.random.default_rng(seed)
    seen={}
    batch=np.arange(n)
    def evaluate(g):
        f=compile_graph(g)
        s=f(F)
        i=s[:,0].argmax(1)
        v=s[batch[:,None],np.zeros((n,2),int) if blind else (1+2*i[:,None]+np.arange(2))]
        v[batch[:,None],np.arange(2),i[:,None]]=-np.inf
        j=v.argmax(2)
        key=np.column_stack((i,j)).tobytes()
        score=V[batch[:,None],i[:,None],np.arange(2),j].sum(1).mean()
        return float(score),-f.size,key,g
    order=list(range(11))
    for _ in range(8):
        for g in order:
            if str(g) not in seen:seen[str(g)]=evaluate(g)
        pop=[]
        keys=set()
        for v in sorted(seen.values(),key=lambda e:e[:2],reverse=True):
            if v[2] not in keys:
                pop.append(v[3])
                keys.add(v[2])
            if len(pop)==8:break
        pick=lambda:pop[int(rng.integers(len(pop)))]
        order=[mutate(pick(),rng,pick()) for j in range(32)]
    return dict(graph=pop[0],candidates=len(seen),decisions=rollouts*len(seen))


def main():
    z=np.load("duel_compress_13141.npy")
    out=[]
    for s in (709,710,711):
        data=training(z,s)
        out.append({"seed":s,"live":search(data,s,False),"blind":search(data,s,True)})
        print(out[-1],file=sys.stderr)
    print(json.dumps(out,indent=1))


if __name__=="__main__":
    main()
