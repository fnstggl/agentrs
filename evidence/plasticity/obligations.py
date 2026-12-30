"""A recurrent graph with a missing expression. Split on its possible return,
propagate the shared delayed state and preserve every compatible expression."""
from collections import Counter,deque
from functools import lru_cache
import numpy as np
from circuit import K,L,N,W,validate,compile_vm,Program,run,sign_fit
from itertools import product

def operation(k,a,b):
    return (min(a,b),max(a,b),min(8,a+b),max(0,a-b),(a+b)//2)[k]

def gates(g):
    a=np.array(g,np.int32)
    validate(a)
    return [tuple(map(int,t)) for t in a.reshape(N,3)]

def append(now,before,terms):
    for op,u,v in terms:
        a=now[u] if u<L else before[u-L]
        b=now[v] if v<L else before[v-L]
        now.append(operation(op,a,b))
    return tuple(now)

def step(ts,s,x):
    return append([x,0,1,4,8],s,ts)

def reachable(ts):
    pending=[L-1]
    nodes=set()
    memory=set()
    while pending:
        p=pending.pop()
        if p in nodes or p<K:continue
        nodes.add(p)
        for j in ts[p-K][1:]:
            if j>=L:memory.add(j-L)
            pending.append(j%L)
    return nodes,memory

def patches(g):
    # All reachable one-instruction replacements plus insertions into any
    # unused node before a consumer. Conditional on this parent, no teacher data.
    ts=gates(g)
    live,_=reachable(ts)
    for node in sorted(live,reverse=True):
        yield tuple(g),node-K
        for free in range(K,node):
            if free not in live:
                for slot in (2,1):
                    a=list(g)
                    a[3*(node-K)+slot]=free
                    yield tuple(a),free-K

@lru_cache(None)
def vocabulary(j):
    # Any typed current edge and all nonconstant prior signals plus self.
    wires=[*range(K+j),L,*range(L+K,L+L)]
    return tuple((k,a,b) for k,a,b in product(range(5),wires,wires) if k==3 or a<=b)

def replace(g,j,expr):
    out=list(map(int,g))
    out[3*j:3*j+3]=expr
    return tuple(out)

def indices(mask):
    while mask:
        t=mask&-mask
        yield t.bit_length()-1
        mask^=t

class Limit(RuntimeError):
    pass

class Site:
    def __init__(self,g,j,cap=2000000):
        if not 0<=j<N:raise ValueError(j)
        self.g=tuple(map(int,g))
        self.j=j
        self.cap=cap
        self.ts=gates(g)
        self.terms=vocabulary(j)
        self.ids=(1<<len(self.terms))-1
        self.cost=Counter()
        self.bucket={}
    def split(self,s,x):
        # Never merge solely by the current output. An alternative can still
        # have a different state, even if all readings so far have agreed.
        key=(s,x)
        if key not in self.bucket:
            before=list(append([x,0,1,4,8],s,self.ts[:self.j]))
            wires=before+[0]*(L-len(before))+list(s)
            if self.cost['term_calls']+len(self.terms)>self.cap:
                raise Limit('work cap reached, compatibility unresolved')
            masks=[0]*9
            for i,(o,a,b) in enumerate(self.terms):
                masks[operation(o,wires[a],wires[b])]|=1<<i
            self.cost['term_calls']+=len(self.terms)
            part=[]
            for h,m in enumerate(masks):
                if m:
                    future=append(before+[h],s,self.ts[self.j+1:])
                    self.cost['propagated']+=1
                    part.append((future,m))
            self.bucket[key]=part
        else:
            self.cost['reuse']+=1
        return self.bucket[key]
    def refine(self,w,y,mask=None):
        if len(w)!=len(y):raise ValueError('invalid tape')
        active=self.ids if mask is None else mask
        states={(0,)*L:active}
        for x,target in zip(w,y):
            after={}
            for s,allowed in states.items():
                for nextstate,bits in self.split(s,int(x)):
                    keep=allowed&bits
                    if keep and nextstate[-1]==target:
                        after[nextstate]=after.get(nextstate,0)|keep
            states=after
            if not states:break
        active=0
        for m in states.values():active|=m
        return active
    def programs(self,mask):
        for i in indices(mask):
            yield replace(self.g,self.j,self.terms[i])

def shortest(p,q,limit=4096):
    """Product search. Return None only after proving behavioral equivalence."""
    a,b=map(gates,(p,q))
    def retain(t):
        saved=reachable(t)[1]
        return lambda s:tuple(v if i in saved else 0 for i,v in enumerate(s))
    left,right=retain(a),retain(b)
    start=((0,)*L,(0,)*L)
    visited={start}
    pending=deque([(start,[])])
    while pending:
        (s,t),w=pending.popleft()
        for x in range(9):
            u,v=step(a,s,x),step(b,t,x)
            if u[-1]!=v[-1]:
                return w+[x]
            pair=left(u),right(v)
            if pair not in visited:
                if len(visited)>=limit:raise Limit('product incomplete')
                visited.add(pair)
                pending.append((pair,w+[x]))
    return None

class Repair:
    """Local verified version space, never a claim of global completeness."""
    def __init__(self,program,tape,sign,cap=2000000):
        if sign not in (-1,1):raise ValueError('orientation')
        self.sign=int(sign)
        self.tape=[]
        self.candidates=None
        self.pending=None
        self.cost=Counter()
        self.cap=cap
        self.parent=tuple(map(int,program))
        for w,y in tape:self.observe(w,y)
    def observe(self,w,y):
        w=list(map(int,w));y=list(map(int,y))
        if not w or len(w)!=len(y) or any(v<0 or v>8 for v in w+y):
            raise ValueError('invalid observations')
        if self.pending is not None and self.pending!=w:raise ValueError('wrong probe')
        self.tape.append((w,y))
        self.pending=None
        if self.candidates is not None:
            previous=self.candidates
            self.candidates=None
            kept=[g for g in previous if self.read(g,w)==y]
            if kept:self.candidates=kept
    def read(self,g,w):
        self.cost['vm_steps']+=len(w)
        return Program.load(compile_vm(g,self.sign)).run(w)
    def complete(self):
        if self.candidates is not None:return self.candidates
        if all(self.read(self.parent,w)==y for w,y in self.tape):
            self.candidates=[self.parent]
            return self.candidates
        for template,j in patches(self.parent):
            s=Site(template,j,self.cap-self.cost['term_calls'])
            keep=s.ids
            self.cost['sites']+=1
            try:
                for w,y in self.tape:
                    keep=s.refine(w,y if self.sign==1 else [8-a for a in y],keep)
                    if not keep:break
            finally:
                self.cost.update(s.cost)
            if keep:
                self.candidates=list(s.programs(keep))
                return self.candidates
        raise ValueError('no exact one-site repair')
    def ask(self):
        if self.pending is not None:raise ValueError('outstanding probe')
        ts=self.complete()
        for t in ts[1:]:
            w=shortest(ts[0],t)
            self.cost['pair_checks']+=1
            if w is not None:
                predicted=[self.read(g,w) for g in ts]
                assert predicted[0]!=predicted[ts.index(t)]
                self.pending=w
                return list(w),predicted
        return None
    def export(self):
        if self.pending is not None:raise ValueError('outstanding probe')
        winner=self.complete()[0]
        if not all(self.read(winner,w)==y for w,y in self.tape):
            raise ValueError('unfaithful export')
        return compile_vm(winner,self.sign)

def from_search(g,x,y,cap=2000000):
    sign=sign_fit(y,run(g,x))
    return Repair(g,list(zip(x,y)),sign,cap)
