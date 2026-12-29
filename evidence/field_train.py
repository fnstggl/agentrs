"""Evolve an executable decision program on actual compression outcomes.
No human data loader is imported by this script.
"""
import numpy as np
import json, sys, time, hashlib
from field_belief import sufficient, append, features, refit, compile_graph, choices

def prefix(pay,act):
    return sufficient(act,np.take_along_axis(pay[:,:4],act[...,None],axis=2)[...,0])


def tree(states,Y,model):
    # Cache the state after every possible observed action prefix. No siblings
    # enter the policy. Identical subproblems need only one likelihood update.
    n=len(states)
    result=[]
    for t in range(6):
        nstep=len(states)
        F=np.concatenate([features(s,model,np.full(len(s),5-t))
                          for s in np.array_split(states,1+nstep//2048)])
        result.append(F.reshape(-1,n,11,2).transpose(1,0,2,3).copy())
        if t<5:
            states=np.concatenate([append(states,np.full(nstep,k),np.tile(Y[:,t,k],nstep//n))
                                   for k in range(2)])
    return result


def evaluate(g,F,Y,ties,blind=False,ids=None):
    policy=compile_graph(g)
    i=np.arange(len(Y)) if ids is None else ids
    seq=np.zeros(len(i),int)
    total=np.zeros(len(i))
    for t,table in enumerate(F):
        if blind:
            x=F[0][i,0].copy()
            x[:,9,:]=(5-t)/5
        else:
            x=table[i,seq]
        j=choices(policy(x),ties[i,t])
        total+=Y[i,t,j]
        seq+=j<<t
    return float(total.mean()/6),seq


def mutate(g,r,other):
    def leaf():
        return int(r.integers(11))
    def op(a,b):
        return [str(r.choice(["add","sub","mul","min","max","div"])),a,b]
    def change(x):
        if isinstance(x,list) and r.random()<.65:
            i=int(r.integers(1,3))
            return [x[0],change(x[1]) if i==1 else x[1],change(x[2]) if i==2 else x[2]]
        y=other if r.random()<.2 else leaf()
        if r.random()<.35:
            return y
        return op(x,y) if r.random()<.5 else op(y,x)
    v=change(g)
    if len(str(v))>320 or compile_graph(v).size>10:
        return op(leaf(),leaf())
    return v


def search(F,Y,tie,seed,blind,limit):
    rng=np.random.default_rng(seed)
    ranks={}
    unique=set()
    order=[int(j) for j in range(11)]
    ix=np.arange(limit)
    for round_id in range(13):
        for g in order:
            if str(g) in ranks:continue
            score,seq=evaluate(g,F,Y,tie,blind,ix)
            key=hashlib.sha256(seq.tobytes()).digest()
            ranks[str(g)]=(score,-compile_graph(g).size,key,g)
        ordered=sorted(ranks.values(),key=lambda x:x[:2],reverse=True)
        unique.clear()
        pop=[]
        for _,_,k,g in ordered:
            if k not in unique:
                unique.add(k)
                pop.append(g)
            if len(pop)>=12:break
        pick=lambda:pop[int(rng.integers(len(pop)))]
        order=[mutate(pick(),rng,pick()) for _ in range(60)]
    # Selection on disjoint development trajectories. Reward only, no latent labels.
    jx=np.arange(2816,len(Y))
    finalists=[(evaluate(g,F,Y,tie,blind,jx)[0],-compile_graph(g).size,g) for g in pop]
    win=max(finalists,key=lambda x:x[:2])
    return dict(graph=win[-1],development=win[0],programs=len(ranks),
                evaluations=limit*len(ranks)+len(jx)*len(pop),frontier=finalists)


def train(seed):
    start=time.perf_counter()
    z=np.load(f"compress_{seed}.npz")
    Y,A=z["pay"],z["act"]
    summary=prefix(Y,A)
    prior=refit(summary[:512])
    F=tree(summary[512:],Y[512:,4:],prior)
    rng=np.random.default_rng(341)
    tie=rng.integers(2,size=(len(Y)-512,6))
    out={}
    for name,blind,n in [("live",False,2816),("blind",True,2816),("short",False,128)]:
        out[name]=search(F,Y[512:,4:],tie,seed+811,blind,n)
        print(name,out[name]["graph"],out[name]["development"],out[name]["programs"],file=sys.stderr)
    out["seconds"]=time.perf_counter()-start
    out["source"]=seed
    return out


if __name__=="__main__":
    print(json.dumps(train(int(sys.argv[1])),indent=1))
