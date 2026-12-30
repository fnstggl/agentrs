"""Invent transitions that preserve predicted answers after hypothetical refitting."""
import numpy as np
from .signal_editor import generate,signals,check,body

def sample(words,idx,y,rng,n=48,length=128):
    # Simulated suffixes sampled without calling the sensor.
    unseen=[tuple(rng.integers(4,size=rng.integers(11,25)).tolist()) for _ in range(length)]
    X=signals(words+unseen)
    a,b,v,_=generate(X,idx,y,True)
    j=rng.integers(len(a),size=n)
    labels=np.where(v[j]==0,rng.integers(2,size=(n,4)),(v[j]>0).astype(int))
    responses=labels[np.arange(n)[:,None],2*X[a[j]]+X[b[j]]]
    training=np.broadcast_to(np.array(y),(n,len(y)))
    if len(y)==16:
        training=np.c_[training,responses[:,56:72]]
    inputs=[words[i] for i in idx]+(words[56:] if len(y)==16 else [])
    check(len(inputs)==32)
    return inputs+unseen,training,responses[:,len(words):]

def addresses(graphs,words):
    n=len(graphs)
    table=np.zeros((n,8,5),dtype=np.int16)
    table[:,:,4]=np.arange(8)
    for i,g in enumerate(graphs): table[i,:len(g),:4]=g
    steps=np.full((max(map(len,words)),len(words)),4,np.int16)
    for j,w in enumerate(words): steps[:len(w),j]=w
    pos=np.zeros((n,len(words)),np.int16)
    for a in steps: pos=table[np.arange(n)[:,None],pos,a]
    return pos

def score(graphs,sims,full=False):
    inputs,Y,goal=sims
    A=addresses(graphs,inputs)
    # Refit every candidate per simulated world at each cap. Correct signs
    # on compressed histograms give exactly the terminal accuracy.
    cells=(A[:,:,None]==np.arange(8)).transpose(0,2,1).astype(np.float32)
    votes=cells[:,:,32:]@(2*goal.T-1).astype(np.float32)
    result=[]
    for n in (16,32):
        heads=cells[:,:,:n]@(2*Y[:,:n].T-1).astype(np.float32)>0
        result.append(((votes*heads).sum(axis=(1,2))+(1-goal).sum())/goal.size)
    return result[1] if full else .5*(result[0]+result[1])

def mutate(g):
    # Split a state using a particular incoming transition. The new state
    # first inherits the parent's continuations. Subsequent edits may diverge.
    for i,row in enumerate(g):
        for a,j in enumerate(row):
            for d in range(min(8,len(g)+1)):
                if j==d: continue
                z=[r[:] for r in g]
                if d==len(g): z.append(g[j][:])
                z[i][a]=d
                yield z,[i,a,j,d]

def invent(words,idx,y,cs,bill):
    rng=np.random.default_rng(616)
    train=sample(words,idx,y,rng)
    val=sample(words,idx,y,rng,n=96,length=256)
    initial=[body(c,bill) for c in cs]
    rank=score(initial,train,len(y)==32)
    order=np.argsort(-rank,kind='stable')
    pool=initial[:]
    lines=[(i,[]) for i in range(len(initial))]
    # Exhaust one-edge edits of each finalist, including a second change
    # after the first. Keep the unsplit finalists available throughout.
    tries=0
    for key in order[:3]:
        g=initial[key]
        edits=[]
        for step in range(2):
            options,info=zip(*mutate(g))
            tries+=len(options)
            q=score(options,train,len(y)==32)
            j=int(q.argmax())
            g=options[j]
            edits=edits+[info[j]]
            pool.append(g)
            lines.append((int(key),edits))
    # Validate on independent simulated devices and synthetic inputs.
    u=score(pool,val,len(y)==32)
    p=int(u.argmax())
    q=int(u[:len(initial)].argmax())
    return pool[p],pool[q],dict(origin=int(lines[p][0]),edits=lines[p][1],tries=tries,
                                expected=float(u[p]),unmodified=float(u[q]))
