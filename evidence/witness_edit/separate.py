"""Decisions for deterministic D01 tasks. Constructive probes require a
declared alphabet, an admissible length range and a separate work cap.
"""
import numpy as np
from itertools import islice
from collections import deque
from dataclasses import dataclass
from edits import fitted,change,round_robin
from lab.graph import Program

HEADS=np.array([[0,0],[0,1],[1,0],[1,1]],int)

def compatible(slots,t,y):
    s=np.asarray(slots)
    if s.ndim!=2 or not np.isin(s,[0,1]).all():raise ValueError('binary slots')
    ids=np.array(t,int)
    y=np.asarray(y)
    if (len(set(t))!=len(t) or len(t)!=len(y) or not np.isin(y,[0,1]).all() or
        (ids<0).any() or (ids>=s.shape[1]).any()):raise ValueError('prefix')
    return np.argwhere((HEADS[:,s[:,ids]]==y).all(2).T)

def partition(slots,versions):
    j,h=versions.T
    return HEADS[h[:,None],slots[j]]

def splits(slots,versions):
    """Count behavioral equivalents once for the decision only. Preserve
    every original program and head for future behavior outside the pool."""
    if not len(versions):raise ValueError('no consistent explanation')
    votes=np.unique(partition(slots,versions),axis=0)
    support=votes.sum(0)
    return np.minimum(support,len(votes)-support)

def guarded_offer(bank,ids,y,plan=None):
    """Usable with the previous prospective planner. At a fixed budget
    require a genuine split whenever possible. Only strength ties may
    be broken by model value. At a positive price stopping is separate.
    """
    v=compatible(bank.s,ids,y)
    if not len(v):return None,'outside support'
    support=splits(bank.s,v)
    if not support.max():return None,'agreement on pool'
    values={} if plan is None else {a:delta for a,_,_,_,delta in plan.options}
    a=max(np.flatnonzero(support==support.max()),key=lambda i:values.get(int(i),0.))
    return int(a),'split'

@dataclass(frozen=True)
class Decision:
    action:tuple|None
    forecast:tuple
    survivors:tuple
    status:str
    work:int

def construct(programs,versions,alphabet,lo,hi,cap):
    """Product exploration with bounded horizon. Merge states only at equal
    depths. Check immediate outputs even on an already seen successor.
    No inference about longer sequences or a different alphabet.
    """
    alphabet=tuple(dict.fromkeys(alphabet))
    if not alphabet or not 1<=lo<=hi<=4096 or cap<0:raise ValueError('bounds')
    keys=tuple((int(j),int(h)) for j,h in versions)
    if not keys:return Decision(None,(),(),'outside support',0)
    ids=tuple(sorted(set(j for j,h in keys)))
    start=tuple(programs[j].initial for j in ids)
    work=0
    queue=deque([((),start)])
    seen={(0,start)}
    while queue:
        path,state=queue.popleft()
        for a in alphabet:
            if work+len(ids)>cap:return Decision(None,(),keys,'inconclusive: cap',work)
            word=path+(a,)
            out={}
            later=[]
            for j,at in zip(ids,state):
                work+=1
                try:
                    future,v=programs[j].step(at,a)
                    if v not in (0,1):raise ValueError('nonbinary')
                except ValueError:
                    return Decision(None,(),keys,'inconclusive: partial program',work)
                later.append(future)
                out[j]=v
            # Score the transition, not a cached terminal state.
            p=tuple(int(HEADS[h,out[j]]) for j,h in keys)
            if len(word)>=lo and min(p)!=max(p):
                return Decision(word,p,keys,'constructed',work)
            q=(len(word),tuple(later))
            if len(word)<hi and q not in seen:
                seen.add(q)
                queue.append((word,q[1]))
    return Decision(None,(),keys,'agreement on declared domain',work)

class Learner:
    """Persistent candidate cache. Exact deterministic responses only.
    Proposals failing type, range or consistency tests still consume work.
    """
    def __init__(self,parents,pool):
        self.pool=list(dict.fromkeys(tuple(w) for w in pool))
        if not self.pool or not all(self.pool):raise ValueError('empty pool or word')
        self.t=[];self.y=[];self.trace=[];self.bills=[];self.transitions=0
        self.programs=[];self.keys=set();self.provenance=[];self.columns=[]
        for p in parents:self._add(p,None)
        if not self.programs:raise ValueError('no valid initial program')

    def _add(self,p,source):
        if p.dump() in self.keys:return 'duplicate'
        self.keys.add(p.dump())
        col=[]
        try:
            fitted(p,(0,1))
            for w in self.pool:
                self.transitions+=len(w)
                v=p.run(w)[-1]
                if v not in (0,1):return 'not binary'
                col.append(v)
        except ValueError:return 'invalid on pool'
        self.programs.append(p)
        self.columns.append(col)
        self.provenance.append(source)
        return 'added'

    @property
    def s(self):return np.array(self.columns,int)

    def survivors(self):return compatible(self.s,self.t,self.y)

    def extend(self,cap):
        if cap<0:raise ValueError('edit cap')
        # Recombine least contradicted parents first. Exact ties are stable.
        s=self.s[:,self.t]
        mistakes=(HEADS[:,s]!=np.array(self.y)).sum(2).min(0)
        order=np.argsort(mistakes,kind='stable')
        roots=[self.programs[k] for k in order]
        numbers={id(p):int(j) for p,j in zip(roots,order)}
        words=0
        for parent,e in islice(round_robin(roots),cap):
            words+=1
            src=(numbers[id(parent)],e)
            start=self.transitions
            try:result=self._add(change(parent,e),src)
            except ValueError:result='invalid edit'
            self.bills.append((src,result,self.transitions-start))
        return words

    def _observe(self,word,bit):
        if bit not in (0,1) or not word:raise ValueError('observation')
        if word not in self.pool:
            # Only represented words can be charged. Unknown outcomes
            # on discarded graphs never become facts about live graphs.
            additions=[]
            active=set(int(j) for j,h in self.survivors())
            for j,p in enumerate(self.programs):
                self.transitions+=len(word)
                try:
                    z=p.run(word)[-1]
                    if z not in (0,1):raise ValueError('invalid extension')
                except ValueError:
                    # Already impossible on an immutable prefix for either head.
                    # The placeholder cannot restore consistency.
                    if j in active:raise
                    z=0
                additions.append(z)
            self.pool.append(word)
            for col,v in zip(self.columns,additions):col.append(v)
        handle=self.pool.index(word)
        if handle in self.t:raise ValueError('paid twice')
        self.t.append(handle);self.y.append(int(bit))

    def seed(self,pairs):
        for word,bit in pairs:self._observe(tuple(word),bit)

    def plan(self,grammar=None):
        a,why=guarded_offer(self,self.t,self.y)
        versions=self.survivors()
        if a is not None:
            p=tuple(map(int,partition(self.s,versions)[:,a]))
            return Decision(self.pool[a],p,tuple(map(tuple,versions.tolist())),why,0)
        if grammar is not None and len(versions):
            return construct(self.programs,versions,*grammar)
        return Decision(None,(),tuple(map(tuple,versions.tolist())),why,0)

    def deploy(self):
        v=self.survivors()
        if not len(v):raise ValueError('unsupported, expand or abstain')
        j,h=min(v.tolist(),key=lambda z:(len(self.programs[z[0]].ops),*z))
        return j,h,Program.load(fitted(self.programs[j],HEADS[h]).dump())

    def move(self,read,grammar=None,edit_cap=0):
        if not len(self.survivors()) and edit_cap:self.extend(edit_cap)
        d=self.plan(grammar)
        if d.action is None:return d
        bit=read(d.action)
        self._observe(d.action,bit)
        remaining=tuple(k for k,y in zip(d.survivors,d.forecast) if y==bit)
        assert len(remaining)<len(d.survivors)
        assert remaining==tuple(map(tuple,self.survivors().tolist()))
        self.trace.append((d,bit,remaining))
        return d
