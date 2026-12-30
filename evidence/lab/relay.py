"""Stream circuit synthesis, no examiner, generator, task identity or target.
Discover reusable binary partitions, then wire and complete new circuits.
"""
from collections import Counter
from itertools import combinations, permutations
from hashlib import sha256
from random import Random
import json
import numpy as np
from .graph import Program
from .policy import STOP, investigate
from .schema import View, Goal

SPACE = (1<<256)-1
WIRES = tuple(sum(((x>>i)&1)<<x for x in range(256)) for i in range(8))


def run(word):
    x=0
    for a in word:
        x=((x<<2)+a)&255
        yield x


def traces(data):
    for word,y in data:
        yield from zip(run(word),y,strict=True)


def cofactor(data):
    """Find sets A of wires where the residual functions f(A=a,B=.)
    take exactly two values. Their row partition is a possible hidden bit.
    Neither a subgraph nor its outputs are provided during practice.
    """
    t=dict(traces(data))
    if len(t)!=256:
        raise ValueError('incomplete commissioning')
    active=[i for i in range(8) if any(t[x]!=t[x^(1<<i)] for x in t)]
    for block in combinations(active,3):
        other=[i for i in active if i not in block]
        if not other:
            continue
        def codes(pins):
            return [sum(((a>>j)&1)<<i for j,i in enumerate(reversed(pins)))
                    for a in range(1<<len(pins))]
        rest=codes(other)
        rows=[tuple(t[v|u] for u in rest) for v in codes(block)]
        if len(set(rows))==2:
            # Complement is arbitrary. The downstream program can invert it.
            yield sum((w!=rows[0])<<i for i,w in enumerate(rows))


def orbit(mask):
    for perm in permutations((0,1,2)):
        m=0
        for x in range(8):
            j=sum(((x>>p)&1)<<i for i,p in enumerate(perm))
            m |= ((mask>>j)&1)<<x
        yield m if not m&1 else 255-m


def learn(episodes):
    counts=Counter()
    for data in episodes:
        counts.update(set(min(orbit(m)) for m in cofactor(data)))
    return {int(m):v for m,v in sorted(counts.items()) if v>=2}


def table(g):
    if type(g) is int:
        return WIRES[g]
    a,b,c=map(table,g[1:])
    def mux(mask,l,r):
        return l^((l^r)&mask)
    p=[SPACE if (g[0]>>i)&1 else 0 for i in range(8)]
    for x in (c,b,a):
        p=[mux(x,l,r) for l,r in zip(p[::2],p[1::2])]
    return p[0]


def fit(g,data):
    v=table(g)
    count=[0,0]
    for x,y in traces(data):
        count[(v>>x)&1]+=2*y-1
    return [int(n>0) for n in count]


def export(g,weights):
    """Compile a DAG of delayed inputs, index arithmetic and small lookup nodes.
    A fresh two-entry terminal readout is the only fitted component at deployment.
    """
    nodes=[]
    def op(*args):
        nodes.append(list(args))
        return len(nodes)-1
    a=op('input')
    older=[op('read',i) for i in range(3)]
    for i,v in enumerate([a]+older[:2]):
        op('write',i,v)
    memo={}
    def build(q):
        key=str(q)
        if key in memo:
            return memo[key]
        if type(q) is int:
            idx=op('gather',([a]+older)[q//2],[(j>>(q%2))&1 for j in range(4)])
        else:
            u,v,w=map(build,q[1:])
            i=op('combine',op('affine',u,4,0),op('affine',v,2,0))
            idx=op('gather',op('combine',i,w),[(q[0]>>j)&1 for j in range(8)])
        memo[key]=idx
        return idx
    out=op('gather',build(g),list(weights))
    return Program(dict(initial=[0]*3,nodes=nodes,out=out)).dump()


def disconnect(g):
    h=json.loads(json.dumps(g))
    if type(h) is int:
        return h
    for j in range(1,4):
        if type(h[j]) is list:
            h[j]=h[j][1]
            return h
    h[1]=h[2]
    return h


class Bank:
    """Bind induced factors to every wire permutation. Build variable-size
    DAGs bottom up. Search bias: disjoint supports and ternary combiners.
    Keep address columns, never answers to a current episode.
    """
    def __init__(self,prior):
        self.prior=prior
        self.nodes=list(range(8))
        self.bindings={}
        self.old={0,255,170,85,204,51,240,15}
        for rule in prior:
            for m in orbit(rule):
                self.old.update((m,255-m))
        for wires in combinations(range(8),3):
            ids=[]
            for m in sorted(self.old):
                if m&1 or m in (0,170,204,240):
                    continue
                ids.append(len(self.nodes))
                self.nodes.append([m,*wires])
            self.bindings[sum(1<<i for i in wires)]=ids
        numbers=list(range(8))
        levels=[list(combinations(numbers,3)),[],[]]
        for p,left in self.bindings.items():
            free=[i for i in numbers if not (1<<i)&p]
            for i,j in combinations(free,2):
                levels[1].extend((a,i,j) for a in left)
            for q,right in self.bindings.items():
                if q>p and not q&p:
                    for i in free:
                        if not (1<<i)&q:
                            levels[2].extend((a,b,i) for a in left for b in right)
        self.triples=np.array(sum(levels,[]),dtype=np.int32)
        self.depth=np.repeat([0,1,2],list(map(len,levels)))
        self.signals=np.unpackbits(np.array([list(table(g).to_bytes(32,'little'))
                                for g in self.nodes],dtype=np.uint8),axis=1,bitorder='little').T.copy()
        self.frozen=set(self.old)
        # Include all polarities of child signals when considering fixed reuse.
        for mask in self.old:
            for flip in range(8):
                self.frozen.add(sum(((mask>>(i^flip))&1)<<i for i in range(8)))

    def make(self,i,m):
        return [int(m),*[self.nodes[j] for j in self.triples[i]]]

    def address(self,x,ix):
        a,b,c=self.triples[ix].T
        t=self.signals[x]
        return (t[a]<<2)+(t[b]<<1)+t[c]


class Search:
    """Maintain partial truth assignments for every consistent wiring.
    Each new observation fixes a free slot or exhibits a contradiction.
    """
    def __init__(self,bank):
        self.bank=bank
        self.ix=np.arange(len(bank.triples),dtype=np.int32)
        self.one=np.zeros(len(self.ix),np.uint8)
        self.zero=self.one.copy()
        self.seen={}
        self.work=Counter(wirings=len(self.ix))

    def update(self,data):
        for x,y in traces(data):
            if x in self.seen:
                if y!=self.seen[x]:
                    raise ValueError('contradictory device')
                continue
            self.seen[x]=y
            if not len(self.ix):
                continue
            self.work['tests']+=len(self.ix)
            bit=np.left_shift(np.uint8(1),self.bank.address(x,self.ix))
            if y:
                self.one|=bit
            else:
                self.zero|=bit
            keep=(self.one&self.zero)==0
            self.ix,self.one,self.zero=self.ix[keep],self.one[keep],self.zero[keep]
        self.work['rejected']=self.work['wirings']-len(self.ix)
        return self

    def programs(self,fixed=False):
        # Complete all unseen cells. Keep the shortest derivation per behavior.
        out={}
        for i,t,z in zip(self.ix.tolist(),self.one.tolist(),self.zero.tolist()):
            free=255^(t|z)
            sub=free
            while True:
                mask=t|sub
                if not fixed or mask in self.bank.frozen:
                    g=self.bank.make(i,mask)
                    self.work['compiled']+=1
                    tab=table(g)
                    if tab not in out:
                        out[tab]=g
                if sub==0:
                    break
                sub=(sub-1)&free
        return out

    def pick(self,programs):
        # Prefer no edit when the original lamp still explains the data.
        for v in (WIRES[0],SPACE^WIRES[0]):
            if all((v>>x)&1==y for x,y in self.seen.items()):
                return 0
        if not programs:
            return 0
        # Minimize expected disagreement after fresh fit under uniform mass
        # over distinct surviving functions. No labels from the examination.
        a=list(programs)
        votes=np.unpackbits(np.array([list(v.to_bytes(32,'little')) for v in a],
                           dtype=np.uint8),axis=1).sum(axis=0,dtype=np.int64)
        majority=np.packbits(votes*2>len(a)).tobytes()
        mode=int.from_bytes(majority,'little')
        self.work['ranked']+=len(a)
        return programs[min(a,key=lambda v:((v^mode).bit_count(),v))]


def signature(values):
    return sha256(json.dumps(values,separators=(',',':')).encode()).hexdigest()


def probe(hyps,turn,rng,fee,cut=False):
    # Ordinary words offered independently of the hidden device. The old
    # fixed disagreement rule remains the incumbent, no trained buyer claim.
    words=[tuple(rng.randrange(4) for _ in range(6)) for i in range(48)]
    sample=list(hyps)
    if len(sample)>128:
        sample=rng.sample(sample,128)
    banks=sample if not cut else sample[:1]
    pred=[Counter(sum(((v>>x)&1)<<i for i,x in enumerate(run(w))) for v in banks)
          for w in words]
    view=View(tuple(enumerate(words)),Goal(0,0),
              tuple((2,(j,)) for j in range(len(words)))+(STOP,),
              (fee,)*len(words)+(0,),8-turn)
    scores=investigate(Disagreement(),pred,view,lambda p,v,a:p[a[1][0]])
    act=max(scores,key=lambda a:(scores[a],a==STOP))
    j=None if act==STOP else act[1][0]
    return j,dict(word=list(words[j or 0]),votes=sorted(pred[j or 0].items()),
                  net=scores[act],offered=len(words),hypotheses=len(hyps),
                  digest=signature([words,[sorted(c.items()) for c in pred]]))


class Disagreement:
    def value(self,c):
        n=sum(c.values())
        return 1-sum(k*k for k in c.values())/(n*n) if n else 0.


def shortcut(data):
    return len({y^(x&1) for x,y in traces(data)})==1


def cold(bank,data,fixed=False):
    if shortcut(data):
        return 0,dict(shortcut=1)
    s=Search(bank).update(data)
    pool=s.programs(fixed)
    return s.pick(pool),dict(s.work)


def episode(bank,initial,ask,seed,masked=False,fee=1):
    """Stop is irrevocable. Return the graph before any further data are released."""
    r=Random(seed)
    data=list(initial)
    events=[]
    if shortcut(data):
        return 0,events,dict(shortcut=1),0
    s=Search(bank).update(data)
    pool=s.programs()
    origin=s.pick(pool)
    for i in range(8):
        j,rec=probe(pool,i,r,fee,masked)
        if j is None:
            break
        rec.update(prefix=signature(data),choice=j)
        events.append(rec)
        w=rec['word']
        observation=(w,ask(w))
        data.append(observation)
        s.update([observation])
        pool=s.programs()
    return s.pick(pool),events,dict(s.work),origin
