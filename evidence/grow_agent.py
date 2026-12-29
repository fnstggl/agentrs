"""Active inference over generated programs. No software simulator import."""
import numpy as np
from word_agent import deploy_from_arrays
from word_control import fit as merge


def infer(bank,traces,base=None):
    if bank is None:return None
    T,G,_,prob=bank
    ids=np.arange(len(T)) if base is None else base[0]
    lamp=np.full((len(ids),4),-1,np.int8) if base is None else base[1].copy()
    for w,obs in traces:
        s=np.zeros(len(ids),np.int16)
        for j,signal in enumerate(obs):
            if j:s=T[ids,s,w[j-1]]
            code=G[ids,s]
            rows=np.arange(len(ids))
            old=lamp[rows,code]
            ok=(old==signal)|((old==-1)&(lamp!=signal).all(1))
            lamp[rows,code]=signal
            if not ok.all():
                if not ok.any():return None
                ids,lamp,s=ids[ok],lamp[ok],s[ok]
    # Each survivor has the same number of constrained lamp symbols.
    p=prob[ids]
    return ids,lamp,p/p.sum()


def complete(y,rng=None):
    free=sorted(set(range(4))-set(y))
    if rng is not None:rng.shuffle(free)
    return [free.pop() if v==-1 else int(v) for v in y]


def export(bank,post,traces):
    if post is None:return None
    ids,_,p=post
    i=int(ids[p.argmax()])
    T,G,N,_=bank
    g=T[i,:N[i]]
    code=G[i,:N[i]]
    observe=[-1]*4
    for word,ys in traces:
        s=0
        for j,v in enumerate(ys):
            if j:s=g[s,word[j-1]]
            assert observe[code[s]] in (-1,v)
            observe[code[s]]=v
    lamps=np.array(complete(observe))[code]
    return dict(graph=g.tolist(),labels=lamps.tolist())


def predictor(e,t):
    if e is None:
        p=merge(t)
        return lambda w:np.asarray([p(x) for x in w])
    g=np.asarray(e["graph"])
    y=np.asarray(e["labels"])
    def predict(words):
        s=np.zeros(len(words),int)
        for a in np.asarray(words).T:s=g[s,a]
        return y[s]
    return predict


def draw(bank,post,rng,k):
    ids,lamp,p=post
    kx=rng.choice(len(ids),size=k,p=p)
    a=bank[0][ids[kx]]
    codes=bank[1][ids[kx]]
    y=np.array([complete(lamp[i],rng) for i in kx])
    return a,np.take_along_axis(y,codes,axis=1)


def distinguish(g,h,y,z):
    """Compare only two hypotheses. Find a shortest distinguishing input."""
    todo=[(0,0,())]
    seen={(0,0)}
    for a,b,w in todo:
        if y[a]!=z[b]:return w
        if len(w)==8:continue
        for cmd,(l,r) in enumerate(zip(g[a],h[b])):
            if (l,r) not in seen:
                seen.add((l,r))
                todo.append((l,r,w+(cmd,)))
    return ()


def pathcodes(g,y,words):
    k=len(g)
    ids=np.arange(k)[:,None]
    s=np.zeros((k,len(words)),int)
    v=np.zeros_like(s,dtype=np.uint64)
    for a in np.asarray(words).T:
        s=g[ids,s,a]
        v=v*4+y[ids,s].astype(np.uint64)
    return v


def generate(bank,post,rng,mode,planned):
    W=rng.integers(4,size=(48,8))
    if post is None or mode=="random":return tuple(W[0].tolist()),None
    g,y=draw(bank,post,rng,96)
    if mode!="entropy":
        for i in range(24):
            w=distinguish(g[i],g[24+i],y[i],y[24+i])
            if w:W[i,:len(w)]=w
    v=pathcodes(g,y,W)
    for word in planned:
        v=65536*v+pathcodes(g,y,[word])
    # Entropy of a joint transcript with fixed prefix. Use fresh samples
    # on every round to reduce dependence between search and assessment.
    order=np.sort(v,axis=0)
    starts=np.vstack((np.ones((1,len(W)),bool),order[1:]!=order[:-1]))
    j,i=np.nonzero(starts.T)
    pos=j*len(g)+i
    freq=np.diff(pos,append=len(g)*len(W))
    measure=np.bincount(j,weights=freq*np.log(freq))
    u=measure.argmin()
    word=tuple(W[u].tolist())
    predictions=[]
    for k in (0,int((v[:,u]!=v[0,u]).argmax())):
        predictions.append(deploy_from_arrays(g[k],y[k])(word))
    return word,predictions


def investigate(bank,run,seed,mode="live"):
    start=tuple(np.random.default_rng(seed).integers(4,size=8).tolist())
    data=[(start,run(start))]
    first=now=infer(bank,data)
    alt=None
    if mode=="swap" and first is not None:
        a,b=draw(bank,first,np.random.default_rng(seed+5111),1)
        alt=deploy_from_arrays(a[0],b[0])
        assert alt(start)==data[0][1]
    choice=first
    audit=[]
    for j in range(3):
        hypothetical=[w for w,_ in data[1:]] if mode=="blind" else []
        rng=np.random.default_rng(seed*100+j)
        word,pred=generate(bank,choice,rng,mode,hypothetical)
        audit.append((len(choice[0]) if choice else 0,pred))
        data.append((word,run(word)))
        now=infer(bank,data[-1:],now) if now else None
        if mode=="blind":choice=first
        elif alt:choice=infer(bank,[(word,alt(word))],choice)
        else:choice=now
    return data,now,audit
