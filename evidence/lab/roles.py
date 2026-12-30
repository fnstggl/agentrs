"""Transfer unlabeled recurrent wiring, then fill holes by active identification.
No host imports, task identifier, latent state labels or evaluator.
"""
from itertools import permutations
from collections import Counter
from random import Random
import numpy as np
from .registers import A,BEAM,BASE,canonical,edit,rank,purchase
from .relay import signature


def abstract(g):
    # Min over register renamings. Sorting the columns quotients alphabet permutations.
    return min(tuple(sorted(zip(*order))) for order in permutations(g)) if g else ()


def learn(graphs):
    histogram=Counter(abstract(g) for g in graphs if g)
    return tuple(t for t,n in histogram.most_common() if n>=2)


def evidence(blocks):
    # A symbol that changed a visible answer at least once must affect latent state.
    return frozenset(x for b in blocks for w,l in b for x,y,z in zip(w[1:],l[1:],l) if y!=z)


def bind(t,active,r):
    columns=[x for x in t if any(x)]
    symbols=list(range(A))
    r.shuffle(columns)
    r.shuffle(symbols)
    if r.random()<.9:
        symbols.sort(key=lambda x:x not in active)
    m=[(0,)*len(t[0])]*A
    for j,c in zip(symbols,columns):
        m[j]=c
    return canonical(zip(*m))


def mutate(g,active,r):
    if not g or r.random()<.34:
        return edit(g,r)
    i,j=r.sample(range(A),2)
    if r.random()<.55:
        # Reassign a command role without corrupting its internal wiring.
        return canonical(tuple(m[j] if k==i else m[i] if k==j else x
                               for k,x in enumerate(m)) for m in g)
    if active:
        i=r.choice(sorted(active))
    if r.random()<.35:
        # Duplicate a partial mechanism on a new command.
        return canonical(tuple(m[j] if k==i else x for k,x in enumerate(m)) for m in g)
    h=list(g)
    u=r.randrange(len(g))
    m=list(h[u])
    m[i]=r.randrange(4)
    h[u]=tuple(m)
    return canonical(h)


def evolve(start,blocks,memory,key,rounds,bill):
    pool=list(start)
    active=evidence(blocks)
    rng=Random(key)
    seen=set(memory)
    for _ in range(rounds):
        options=list(pool)
        for j in range(384):
            if j<96 and memory:
                g=bind(rng.choice(memory),active,rng)
            else:
                g=mutate(rng.choice(pool),active,rng)
            options.append(g)
        options=list(dict.fromkeys(options))
        bill['proposals']+=384
        bill['rejected']+=384+len(pool)-len(options)
        _,s,l=rank(options+[()]*(384+BEAM-len(options)),blocks,bill)
        # Only ties and near ties can be influenced by a recurring template.
        s=s[:len(options)].copy()
        if seen:
            for i in np.flatnonzero(s<=np.partition(s,min(len(s)-1,BEAM-1))[min(len(s)-1,BEAM-1)]+.8):
                if abstract(options[i]) in seen:
                    s[i]-=.8
        ids=np.argsort(s,kind='stable')[:BEAM]
        pool=[options[i] for i in ids]
    return tuple(pool),l[ids],s[ids]


def investigate(first,memory,key,ask):
    pool=(BASE,())
    bill=Counter()
    groups=[first]
    events=[]
    for k in range(4):
        pool,l,s=evolve(pool,groups,memory,f'{key}/prior/{k}',4,bill)
        batch=[]
        for j in range(2):
            rng=Random(f'{key}/offer/{k}/{j}')
            words=[[rng.randrange(A) for _ in range(10)] for _ in range(48)]
            i,receipt=purchase(pool,l,s,words,bill)
            if i is None:
                return pool,events,sum(groups[1:],[])+batch,bill
            w=words[i]
            events.append(receipt)
            batch.append([w,ask(w)])
        groups.append(batch)
    return pool,events,sum(groups[1:],[]),bill


class Updated:
    """Invalidate on every receipt. No branch can export before assimilation."""
    def __init__(self,pool,blocks,memory,key):
        self.pool=tuple(pool)
        self.blocks=tuple(blocks)
        self.memory=memory
        self.key=key
        self.current=None
        self.bill=Counter()
        self.log=[]

    def listen(self,block):
        if self.current is None and self.log:
            raise RuntimeError('pending assimilation')
        self.blocks+= (block,)
        self.current=None

    def refresh(self,rounds):
        if self.current is not None:
            return self.current
        n=sum(map(len,self.blocks))
        self.pool,_,_=evolve(self.pool,self.blocks,self.memory,f'{self.key}/update/{n}',rounds,self.bill)
        self.current=signature(self.blocks)
        self.log.append([n,self.current,signature(self.pool)])
        return self.current

    def export(self):
        if self.current is None or self.current!=signature(self.blocks):
            raise RuntimeError('stale population')
        return self.pool
