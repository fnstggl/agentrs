"""Construct missing intermediate observations by inverting the enclosing circuit."""
from learner import *
from functools import lru_cache

@lru_cache(maxsize=1)
def layouts():
    return [(np.array([i for i,(u,k) in enumerate(BRANCH)
                       if len(u)==n and k==threshold and sum(t<8 for t in u)==raw]),
             n,threshold,raw) for n in (2,3) for threshold in range(1,n+1)
            for raw in range(n)]

def required(words,y):
    """Bit masks per (polarity, enclosing circuit, trace). Each proof is necessary."""
    words=np.array(words,dtype=np.uint32)[None,:]
    labels=np.array(y,dtype=np.uint32)
    obs=np.stack([labels,TAIL^labels])[:,None,:]
    yes=np.zeros((2,WIDTH,len(y)),np.uint32)
    no=np.zeros_like(yes)
    impossible=np.zeros_like(yes)
    for jj,n,k,raw in layouts():
        lag=np.array([BRANCH[j][0] for j in jj],dtype=np.uint32)
        # Condition on the raw input slot values. No use of the unknown stage.
        fixed=np.zeros((len(jj),10,len(y)),np.int16)
        for i in range(raw):
            fixed+=((words[:,None,:]>>(14+np.arange(10,dtype=np.uint32)[None,:,None]-lag[:,i,None,None]))&1).astype(np.int16)
        def pack(a):
            return (a.astype(np.uint32)<<np.arange(10,dtype=np.uint32)[None,:,None]).sum(1,dtype=np.uint32)
        missing=n-raw
        hi=obs&pack(fixed+missing==k)
        lo=(TAIL^obs)&pack(fixed==k-1)
        impossible[:,jj]=(obs&pack(fixed+missing<k))|((TAIL^obs)&pack(fixed>=k))
        for i in range(raw,n):
            shift=14-(lag[:,i,None]-8)
            yes[:,jj]|=hi<<shift
            no[:,jj]|=lo<<shift
    return yes,no,impossible

def rank(states,words,y,style,seed):
    best=np.minimum(states,10*len(words)-states).min(0)
    if style=='random':
        return np.random.default_rng(seed).permutation(WIDTH),None
    if style=='forward':
        return np.argsort(best,kind='stable'),None
    yes,no,bad=required(words,y)
    conflicts=(np.bitwise_count(yes&no)+np.bitwise_count(bad)).sum(2)
    # A local contradiction disproves the context even with an unlimited child.
    feasible=(conflicts==0).any(0)
    informative=np.bitwise_count(yes|no).sum(2).max(0).astype(float)
    order=np.lexsort((-informative,best,~feasible))
    return order,int(feasible.sum())

def fill(m,x,j):
    u,k=BRANCH[j]
    return logic([m<<(a-8) if a>=8 else x<<a for a in u],k)

class Repair(Search):
    def __init__(self,donor=None,style='inverse'):
        super().__init__(donor)
        self.style=style
        self.contexts=[]
        self.ledger=[]
        self.losses=np.empty((0,M),dtype=np.int32)
    def observe(self,w,y):
        super().observe(w,y)
        if w and self.contexts:
            self.losses+=self.evaluate(self.contexts,w,y,self.memo[:,-len(w):])
    def evaluate(self,contexts,w,y,mem):
        self.work+=len(contexts)*M*len(w)
        x=np.asarray(w,dtype=np.uint32)
        t=np.asarray(y,dtype=np.uint32)
        return np.stack([np.bitwise_count(((fill(mem,x,j)>>14)&TAIL)^t).sum(1,dtype=np.int32) for j in contexts])
    def reopen(self,count=4):
        if not self.open or self.top()[0][1]==0:return
        stages=self.risk[M:].reshape(-1,WIDTH)
        order,valid=rank(stages,self.words,self.labels,self.style,len(self.words))
        take=[int(i) for i in order if i not in self.contexts][:count]
        self.ledger.append([len(self.words),valid,take])
        self.ranks+=stages.size
        self.contexts+=take
        self.losses=np.vstack((self.losses,self.evaluate(take,self.words,self.labels,self.memo)))
    def top(self,n=1):
        if not self.contexts:return super().top(n)
        # Deduplicate crossings with the forward beam. Count both evaluations.
        extra=M+np.asarray(self.contexts)[:,None]+np.arange(M)[None,:]*WIDTH
        extra[:,self.open]=-1
        valid=extra>=0
        ids=np.r_[self.ids,extra[valid]]
        risk=np.r_[self.risk,self.losses[valid]]
        loss=np.minimum(risk,10*len(self.words)-risk)
        self.ranks+=len(ids)
        return [(int(ids[i]),int(loss[i]),int(risk[i]>len(self.words)*5)) for i in choose(loss,ids)[:n]]
    def snapshot(self):
        r=super().snapshot()
        r.update(contexts=list(self.contexts),inversions=list(self.ledger),
                 count=r['count']+len(self.contexts)*(M-len(self.open)))
        return r
