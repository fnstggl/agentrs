"""Host-only synthetic controller. No imports from the learner."""
from random import Random
from itertools import product

def device(seed,kind,book):
    rng=Random(f'workstation/inputs/{seed}')
    lights=rng.sample(range(4),3)
    source=[rng.sample(range(3),3)+[s] for s in range(3)]
    b=dict(graph=source,labels=lights)
    setup=[]
    for i in range(8):
        w=[source[0][:3].index(i%3),i//3]
        w+=rng.choices(range(3),k=4)
        setup.append(tuple(w))
    if kind in ('keep','relabel'):
        return b,dict(graph=source,labels=lights if kind=='keep' else lights[1:]+lights[:1]),setup
    r=Random(f'workstation/edges/{kind}/{seed}')
    n={'practice':2,'loop':4,'branch':5,'foreign':4}[kind]
    roles=r.sample(book,n-1)
    row=[[0,1,2,Random(f"activation/{seed}").randrange(3)]]+roles
    nxt=[[0,0,0,1]]
    for i in range(1,n):
        dest=[(i+1)%n,0,i,r.randrange(n)]
        if kind=='branch':
            dest=[(i+1)%n,r.randrange(n),r.randrange(n),r.randrange(n)]
        r.shuffle(dest)
        nxt.append(dest)
    states=[(0,0)]
    index={(0,0):0}
    g,y=[],[]
    for mode,s in states:
        edges=[]
        for a in range(4):
            k=row[mode][a]
            dest=(nxt[mode][a],source[s][k])
            if dest not in index:
                index[dest]=len(states)
                states.append(dest)
            edges.append(index[dest])
        g.append(edges)
        y.append(lights[s])
    return b,dict(graph=g,labels=y),setup

def catalog(h):
    # Same one-button frequencies in the two catalogs. Only combinations differ.
    rng=Random(f'workstation/catalog/{h}')
    allrows=list(product(range(3),repeat=4))
    groups={}
    for k in allrows:
        groups.setdefault(tuple((x-k[0])%3 for x in k),[]).append(k)
    chosen=rng.sample(list(groups.values()),6)
    return [sum(chosen[i:i+3],[]) for i in (0,3)]
