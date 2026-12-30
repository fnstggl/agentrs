"""Active interface induction on six binary contacts, not a list of gates."""
from .factor import *
from lab.interlock import scores
import random
class Exhausted(Exception):
    pass

def identify(ask,rng,cache,cap=67):
    """Learn the effects of interventions on an unknown three-contact update.
    A reset and six zeros leave the system in state 0. The terminal sensor
    responds to a single disjoint input. No reset experiment exceeds 8 frames.
    """
    def pay(pre,x,r):
        key=pre+(int(x),int(r))
        if key not in cache:
            if len(cache)>=cap:raise Exhausted
            cache[key]=int(ask(key))
        return cache[key]
    def separate(f,l,r):
        check(f(l)!=f(r))
        while (l^r).bit_count()>1:
            diff=[i for i in range(6) if bit(l^r,i)]
            x=l^sum(1<<i for i in diff[:len(diff)//2])
            if f(l)==f(x):l=x
            else:r=x
        return (l^r).bit_length()-1
    read0=lambda x:pay(ZERO,0,x)
    polarity=read0(0)
    d=separate(read0,0,63)
    # Search for a distinguishable prefix and an informative suffix.
    find=None
    for i in range(cap):
        x=int(rng.integers(1,64))
        for end in (0,63):
            if pay(ZERO,x,end)!=read0(end):
                find=(x,end)
                break
        if find:break
    if not find:raise Exhausted
    trigger,end=find
    pre=(ZERO,ZERO[1:]+(trigger,))
    def write(s,x):
        return pay(pre[s],x,end)^read0(end)
    live=1<<separate(lambda x:write(0,x),0,trigger)
    while live.bit_count()<3:
        a=int(rng.integers(64))
        b=a&live
        for s in (0,1):
            if write(s,a)!=write(s,b):
                live|=1<<separate(lambda x:write(s,x),a,b)
                break
    check(not bit(live,d))
    T=np.array([[write(s,x&live) for x in range(64)] for s in range(2)])
    O=np.array([[pay(ZERO,v,x&(1<<d))^polarity for x in range(64)] for v in (0,trigger)])
    while len(cache)<cap:
        word=tuple(map(int,rng.integers(0,64,8)))
        cache[word]=int(ask(word)) if word not in cache else cache[word]
    for word,y in cache.items():
        s=0
        for x in word[:-1]:s=T[s,x]
        check(O[s,word[-1]]==y^polarity)
    return T,O

def raw_input(i):
    return Program(dict(initial=[],nodes=[['input'],['gather',0,[bit(x,i) for x in range(64)]]],out=1)).dump()

class Generator:
    """Construct anonymous candidate circuits from practice effects.
    No named clock, accumulator, latch, logic operator or transition list.
    """
    def __init__(self,memory):
        templates=list(memory.generate())
        self.joints=set(memory.counts)
        self.items=[(None,(i,i,i,i)) for i in range(6)]+[(c,b) for c,b,w in templates]
        self.practiced=np.array([c is None or c in self.joints for c,b in self.items])
        self.bindings=np.array([b for c,b in self.items],dtype=np.uint8).T
        self.codes=np.array([c or (0,0,12) for c,b in self.items],dtype=np.uint8).T
        check(len(self.items)<=50000)
    def raw(self,i,mode='live'):
        c,b=self.items[i]
        if c is None:return raw_input(b[-1])
        return compile_vm(c,b,cut=mode=='cut',sham=mode=='sham')
    def simulate(self,ids,words):
        a,b,c,d=self.bindings[:,ids,None]
        g,h,o=self.codes[:,ids,None]
        W=np.array(words,dtype=np.uint8).T
        s=np.zeros((len(ids),len(words)),np.uint8)
        for x in W[:-1]:
            z=(g>>(((x>>a)&1)+2*((x>>b)&1)))&1
            s=(h>>(s+2*z+4*((x>>c)&1)))&1
        return (o>>(s+2*((W[-1]>>d)&1)))&1
    def fit(self,data,which='joined',donor=None):
        ids=np.arange(len(self.items))
        if which=='whole':ids=ids[self.practiced]
        if which=='deleted':ids=ids[:6]
        if which=='transfer':
            ids=np.array([j for j,(c,b) in enumerate(self.items) if c==donor])
        x,y=zip(*data)
        val=self.simulate(ids,x)
        loss,heads=scores(val,y)
        tied=np.flatnonzero(loss==loss.min())
        good=ids[tied]
        # Match the incumbent exactly, except for deterministic tie order.
        rng=random.Random(857)
        ref=[[rng.randrange(64) for _ in range(12)] for _ in range(128)]
        v=self.simulate(good,ref)
        pred=np.take_along_axis(heads[tied],v,axis=1)
        risk=np.sum((pred-pred.mean(0))**2,axis=1)
        priority=self.bindings[3,good]!=0 if which!='transfer' else np.zeros(len(good))
        choice=np.lexsort((risk,priority))[0]
        return int(good[choice]),dict(attempts=len(ids),ties=len(tied),errors=int(loss.min()),
                                 forecasts=int(val.size+v.size))
