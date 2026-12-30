"""The learner sees an anonymous port. No filter code or unpurchased responses."""
from core import *
from functools import lru_cache

WIDTH=len(BRANCH)
M=len(FLAT)
def graph(i):
    if i<M:
        return FLAT[i],None
    a,b=divmod(i-M,WIDTH)
    return FLAT[a],BRANCH[b]

def choose(err,ids):
    # Stable tie order: shorter programs, then order of introduction.
    return np.lexsort((np.arange(len(err)),sizes[ids],err))

sizes=np.r_[np.array([len(u) for u,k in FLAT]),
            (np.array([len(u) for u,k in FLAT])[:,None]+np.array([len(u) for u,k in BRANCH])[None,:]).reshape(-1)]
def sample_words(seed,n,blocked):
    # Unrestricted proposals including random burst and isolated perturbations.
    rng=np.random.default_rng(seed)
    have=set(blocked)
    out=[]
    while len(out)<n:
        bits=rng.random(24)<rng.uniform(.08,.92)
        if len(out)%3==1:
            for i in range(1,24):
                if rng.random()<.55:bits[i]=bits[i-1]
        if len(out)%3==2 and out:
            p=out[int(rng.integers(len(out)))]
            v,p2=rng.choice(24,2,replace=False)
            w=p^(1<<int(v))^(1<<int(p2))
        else:
            w=int(bits @ (1<<np.arange(24)))
        if w not in have:
            out.append(w)
            have.add(w)
    return out

class Search:
    """Carry evaluated circuits and update every loss. Only evaluate fresh evidence once."""
    def __init__(self,donor=None):
        self.donor=donor
        self.words=[]
        self.labels=[]
        self.ids=np.arange(M)
        self.risk=np.zeros(M,dtype=np.int32)
        self.memo=np.empty((M,0),np.uint32)
        self.open=[]
        self.work=0
        self.ranks=0
    def observe(self,w,y):
        if not w:return
        check(len(w)==len(y) and not set(w)&set(self.words) and len(set(w))==len(w))
        x=np.array(w,dtype=np.uint32)
        t=table(w)
        self.memo=np.concatenate((self.memo,t),1)
        self.words.extend(w)
        self.labels.extend(y)
        if self.open:
            b=expand(x,t[self.open]).reshape(-1,len(x))
            t=np.concatenate((t,b))
        self.risk+=np.bitwise_count(((t>>14)&TAIL)^np.array(y,dtype=np.uint32)).sum(1,dtype=np.int32)
        self.work+=t.size
    def grow(self,n,mode='ordered',seed=0):
        # Build a bank of delayed copies only after the elementary language fails.
        loss=np.minimum(self.risk[:M],10*len(self.words)-self.risk[:M])
        if loss.min()==0 or mode=='flat':return
        rank=choose(loss,np.arange(M))
        self.ranks+=M
        if mode=='random':
            rank=np.random.default_rng(seed).permutation(M)
        starts=[] if self.donor is None else [FLAT.index(self.donor)]
        take=list(dict.fromkeys(starts+[int(i) for i in rank if i not in self.open]))
        take=[i for i in take if i not in self.open][:n]
        for start in range(0,len(take),24):
            f=take[start:start+24]
            v=expand(np.array(self.words,dtype=np.uint32),self.memo[f])
            b=np.bitwise_count(((v>>14)&TAIL)^np.array(self.labels,dtype=np.uint32)).sum(-1,dtype=np.int32)
            self.risk=np.r_[self.risk,b.reshape(-1)]
            self.ids=np.r_[self.ids,(M+np.array(f)[:,None]*WIDTH+np.arange(WIDTH)).reshape(-1)]
            self.open+=f
            self.work+=v.size
    def top(self,n=1):
        loss=np.minimum(self.risk,10*len(self.words)-self.risk)
        self.ranks+=len(loss)
        rank=choose(loss,self.ids)[:n]
        return [(int(self.ids[i]),int(loss[i]),int(self.risk[i]>len(self.words)*5)) for i in rank]
    def snapshot(self):
        return dict(best=self.top()[0],opened=self.open[:],count=len(self.ids),work=self.work,ranks=self.ranks)

def scores(beam,words):
    return np.stack([predict(graph(i),words)^(TAIL*flip) for i,r,flip in beam])

def features(hyp,queries,probes):
    # Diversity in the predicted consequences for independent future uses.
    pred=scores(hyp,queries)
    future=scores(hyp,probes)
    k=len(hyp)
    mass=np.exp(-.55*(np.array([r for i,r,f in hyp])-hyp[0][1]))
    mass=mass/mass.sum()
    dist=np.bitwise_count(pred[:,None,:]^pred[None,:,:])
    apart=np.bitwise_count(future[:,None,:]^future[None,:,:]).mean(2)/10
    whole=(future[:,None,:]!=future[None,:,:]).mean(2)
    splits=dist>0
    w=mass[:,None]*mass[None,:]
    def avg(x):return (x*w[:,:,None]).sum((0,1))
    ordinary=avg(dist)/10
    base=np.array(queries,dtype=np.uint32)
    density=np.bitwise_count(base).astype(float)/24
    changes=np.bitwise_count((base^(base>>1))&0x7fffff).astype(float)/23
    phi=np.stack([ordinary,avg(splits),avg(splits*whole[:,:,None]),avg(splits*apart[:,:,None]),
                  avg(dist*whole[:,:,None])/10,avg(dist*apart[:,:,None])/10,
                  ((dist[0]>0)*mass[:,None]).sum(0),np.std(dist[0],0)/10,
                  np.abs(density-.5),changes,changes**2,density,ordinary*changes,
                  avg(splits)*changes,ordinary*np.abs(density-.5)],axis=1)
    return pred,future,phi

def resolution(hyp,pred,future,labels,targets):
    # Counterfactual training targets from REAL practice outcomes only.
    r=np.array([r for _,r,_ in hyp])
    hit=(future==np.asarray(targets)).mean(1)
    pick=(r[:,None]+np.bitwise_count(pred^np.array(labels,dtype=np.uint32))).argmin(0)
    return hit[pick]-hit[0]

def offer(search,seed,blocked,weights,policy):
    opts=sample_words(seed,24,blocked)
    proxy=sample_words(seed+100000,32,blocked+opts)
    hyp=search.top(32)
    p,_,f=features(hyp,opts,proxy)
    if policy=='passive':j=0
    elif policy=='disagree':j=int(f[:,0].argmax())
    elif policy=='reverse':j=int((f@weights).argmin())
    else:j=int((f@weights).argmax())
    alt=next((i for i in range(1,len(hyp)) if p[i,j]!=p[0,j]),1)
    return opts[j],dict(candidates=[hyp[0],hyp[alt]],forecast=[int(p[0,j]),int(p[alt,j])],
        index=j,proposed=len(opts),forecast_work=len(hyp)*(len(opts)+len(proxy)),utility=float(f[j]@weights))
