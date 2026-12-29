"""Interaction, belief revision, graph export. No environment imports."""
import numpy as np
from word_control import fit as merge


def states(T,words):
    """Aligned action sequence at every row of T."""
    idx=np.arange(len(T))[:,None]
    s=np.zeros((len(T),len(words)),dtype=np.int16)
    path=[]
    for a in np.asarray(words).T:
        s=T[idx,s,a[None,:]]
        path.append(s)
    return np.stack(path,axis=-1)


def posterior(lib,traces,base=None):
    T,prior,_,_=lib
    active=np.arange(len(T)) if base is None else base[0]
    n=len(active)
    # An observed symbol for each visited state, with -1 for never observed.
    lab=np.full((n,T.shape[1]),-1,np.int8)
    if base is not None:lab=base[2].copy()
    rows=np.arange(n)
    for w,obs in traces:
        s=np.zeros(len(active),dtype=np.int16)
        for i,y in enumerate(obs):
            if i:s=T[active,s,w[i-1]]
            old=lab[rows,s]
            good=(old<0)|(old==y)
            lab[rows,s]=y
            if not good.all():
                active,s,lab=active[good],s[good],lab[good]
                rows=rows[:len(active)]
                if len(active)==0:return None
    p=prior[active]*np.power(.25,(lab>=0).sum(1))
    return active,p/p.sum(),lab


def deploy(lib,idx,traces):
    """Freeze the selected transition table. Drop all posterior labels
    and refit each visited state's output from the supplied raw traces.
    """
    if idx<0:
        p=merge(traces)
        return lambda words:np.array([p(w) for w in words])
    T,_,_,sizes=lib
    g=T[idx,:sizes[idx]].copy()
    counts=np.zeros((len(g),4),int)
    for w,o in traces:
        s=0
        for i,y in enumerate(o):
            if i:s=g[s,w[i-1]]
            counts[s,y]+=1
    labels=counts.argmax(1)
    labels[counts.sum(1)==0]=counts.sum(0).argmax()
    def predict(words):
        s=np.zeros(len(words),int)
        for a in np.asarray(words).T:
            s=g[s,a]
        return labels[s]
    predict.graph=g.tolist()
    predict.labels=labels.tolist()
    return predict


def select(post):
    if post is None:return -1
    ids,p,_=post
    return int(ids[p.argmax()])


def sample(lib,post,rng,k):
    ids,p,lab=post
    pick=rng.choice(len(p),size=k,p=p)
    graphs=lib[0][ids[pick]]
    known=lab[pick]
    lamps=np.where(known<0,rng.integers(4,size=known.shape,dtype=np.int8),known)
    return graphs,known,lamps


def assess(sampled,words,planned=(),weight=.5):
    """Probability that an invented experiment falsifies a different
    plausible machine, plus coverage of previously unmeasured states.
    Blind planning discounts pairs already distinguished in simulated runs.
    """
    T,lab,lamps=sampled
    n=len(T)//2
    A,B=T[:n],T[n:]
    rows=np.arange(n)[:,None,None]
    known=lab[n:].copy()
    visited=lab[:n]>=0
    valid=np.ones(n,bool)
    if len(planned):
        u=states(A,planned).reshape(n,-1)
        v=states(B,planned).reshape(n,-1)
        k=np.arange(n)
        for s,t in zip(u.T,v.T):
            y=lamps[k,s]
            old=known[k,t]
            valid&=(old<0)|(old==y)
            known[k,t]=y
            visited[k,s]=True
    a,b=states(A,words),states(B,words)
    actual=lamps[rows,a]
    forecast=known[rows,b]
    bad=((forecast>=0)&(actual!=forecast)).any(2)
    new=~visited[rows,a]
    for j in range(1,a.shape[-1]):
        new[:,:,j]&=~(a[:,:,:j]==a[:,:,j,None]).any(2)
        bad|=((b[:,:,:j]==b[:,:,j,None])&(actual[:,:,:j]!=actual[:,:,j,None])).any(2)
    risk=(bad&valid[:,None]).mean(0)
    cover=new.sum(2).mean(0)/a.shape[2]
    return weight*risk+(1-weight)*cover,risk,cover


def invent(lib,post,rng,planned,weight,particles=32):
    """Generate 24 action programs, mutate 24 descendants, select by simulation."""
    w=rng.integers(4,size=(24,8))
    if post is None:
        return tuple(w[0].tolist()),None
    latent=sample(lib,post,rng,2*particles)
    V,R,C=assess(latent,w,planned,weight)
    elite=np.argsort(-V,kind="stable")[:6]
    m=w[rng.choice(elite,24)].copy()
    for _ in range(2):
        row=np.arange(len(m))
        col=rng.integers(8,size=len(m))
        m[row,col]=(m[row,col]+rng.integers(1,4,size=len(m)))%4
    second=assess(latent,m,planned,weight)
    V,R,C=[np.r_[a,b] for a,b in zip((V,R,C),second)]
    i=V.argmax()
    word=tuple(np.concatenate((w,m))[i].tolist())
    # Two sampled continuations (including hidden readout uncertainty).
    graphs,_,lamps=latent
    pred=lamps[np.arange(len(graphs))[:,None],states(graphs,[word])[:,0]]
    j=(pred!=pred[0]).sum(1).argmax()
    return word,dict(refute=float(R[i]),coverage=float(C[i]),
                     predictions=[pred[0].tolist(),pred[j].tolist()])


def interact(lib,run,seed,mode="live",weight=.5,steps=3):
    """Adaptively try sequences, exposing observations of actual actions
    only. 'imagine' supplies another consistent world's replies to the
    planner. The export and its refit always receive truthful outcomes.
    """
    rng=np.random.default_rng(seed)
    start=tuple(rng.integers(4,size=8).tolist())
    traces=[(start,run(start))]
    actual=posterior(lib,traces)
    first=actual
    alt=None
    seen=traces.copy()
    if mode=="imagine" and first is not None:
        a,_,y=sample(lib,first,np.random.default_rng(seed+914),1)
        alt=deploy_from_arrays(a[0],y[0])
        assert alt(start)==traces[0][1]
    records=[]
    for i in range(steps+1):
        records.append(dict(idx=select(actual),alive=len(actual[0]) if actual else 0))
        if i==steps:break
        use=actual
        planned=[]
        if mode=="blind":
            use=first
            planned=[w for w,_ in traces[1:]]
        if mode=="imagine":use=posterior(lib,seen)
        if mode=="random":use=None
        rr=np.random.default_rng(seed*100+i+1)
        word,expect=invent(lib,use,rr,planned,weight[i] if isinstance(weight,list) else weight)
        records[-1]["forecast"]=expect
        traces.append((word,run(word)))
        if mode=="imagine":seen.append((word,alt(word) if alt else traces[-1][1]))
        actual=posterior(lib,traces[-1:],actual) if actual else None
    return traces,records


def deploy_from_arrays(table,labels):
    def run(word):
        s=0
        out=[int(labels[s])]
        for a in word:
            s=table[s][a]
            out.append(int(labels[s]))
        return tuple(out)
    return run
