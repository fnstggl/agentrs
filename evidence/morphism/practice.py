"""Independent small controllers. Training returns paid traces, never action labels."""
from random import Random

GROUPS=range(8)


def source(rng):
    n=rng.randrange(4,6)
    commands=rng.sample(range(4),4)
    states=[0]+rng.sample(range(1,n),n-1)
    labels=rng.sample(range(4),rng.randrange(2,4))
    colors=[labels[i%len(labels)] for i in range(n)]
    rng.shuffle(colors)
    g=[[0]*4 for _ in states]
    for i,u in enumerate(states):
        for a,v in zip(commands,(states[(i+1)%n],states[i-1],rng.randrange(n),rng.randrange(n))):
            g[u][a]=v
    return dict(graph=g,labels=colors)


def instrument(rng,base):
    graph=[row[:] for row in base['graph']]
    lamps=base['labels'][:]
    n=len(graph)
    s,a=rng.randrange(n),rng.randrange(4)
    v=rng.choice([j for j in range(n) if j!=graph[s][a]])
    action=rng.randrange(16)
    if action==0:
        pass
    elif action==1:
        lamps=[(x+1)%4 for x in lamps]
    elif action<8:
        graph[s][a]=v
    else:
        # The fresh state can have only one incoming edge in practice.
        graph.append(graph[v][:])
        lamps.append(lamps[v])
        j=rng.randrange(4)
        graph[n][j]=rng.choice([k for k in range(n) if lamps[k]!=lamps[graph[n][j]]])
        graph[s][a]=n
    def ask(word):
        q=0
        out=[lamps[q]]
        for token in word:
            q=graph[q][token]
            out.append(lamps[q])
        return out
    return ask


def experience(h,i):
    r=Random(684682000+50000*h+i)
    base=source(r)
    ask=instrument(r,base)
    def buy(length,n):
        words=r.sample(range(4**length),n)
        seq=[[(v>>(2*j))&3 for j in range(length)] for v in words]
        return [(w,ask(w)) for w in seq]
    rows=buy(5,8)+buy(6,8)
    if i%2:
        rows+=buy(7,16)
    future=buy(9,32)
    return base,rows,future
