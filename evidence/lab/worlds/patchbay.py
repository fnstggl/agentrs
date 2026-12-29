"""Development-only protocol tasks for graph revision.

One operation advances around a ring. Three others route a message elsewhere.
A lamp can have the same value at multiple positions. Practice changes one
route. Compound redirects into a second changed route. Nested installs an
extra copy of a state with a different exit, fed from two earlier states.
Public inputs, lamp codes and nonzero states are separately permuted.
No search routine, model prediction, task identifier or exam enters a machine.
"""
from random import Random


def _minimal(graph,lamps):
    ids=lamps
    while True:
        symbols={}
        nxt=[]
        for v,row in zip(ids,graph):
            key=(v,tuple(ids[j] for j in row))
            nxt.append(symbols.setdefault(key,len(symbols)))
        if len(symbols)==len(set(ids)):
            return len(symbols)==len(graph)
        ids=nxt


def _shape(graph):
    # Number by first discovery from reset. The alphabet remains fixed.
    states=[0]
    ids={0:0}
    edges=[]
    for i in states:
        for s in graph[i]:
            if s not in ids:
                ids[s]=len(states)
                states.append(s)
            edges.append(ids[s])
    return tuple(edges)


def _one_edit(old,goal):
    # Exclude machines that only look composite because of state numbering.
    temp=[row[:] for row in old]
    identity=_shape(goal)
    for row in temp:
        for j,dst in enumerate(row):
            for k in range(len(temp)):
                row[j]=k
                if _shape(temp)==identity:
                    return True
            row[j]=dst
    return False


def _difference(g,h,lamps,length=6):
    """Exact probability of a terminal mismatch on uniform input strings."""
    dist={(0,0):1}
    for _ in range(length):
        nxt={}
        for (u,v),mass in dist.items():
            for edge in zip(g[u],h[v]):
                nxt[edge]=nxt.get(edge,0)+mass
        dist=nxt
    return sum(m for (i,j),m in dist.items() if lamps[i]!=lamps[j])/4**length


def _base(r):
    n=r.randrange(6,9)
    k=r.randrange(2,4)
    while True:
        lights=[i%k for i in range(n)]
        r.shuffle(lights)
        # All positions can reach each other via the first operation alone.
        graph=[[(i+1)%n,(i-1)%n,r.randrange(n),r.randrange(n)] for i in range(n)]
        if _minimal(graph,lights):
            return graph,lights


def _route(g,r):
    s=r.randrange(len(g))
    a=r.randrange(1,4)
    dst=r.choice([v for v in range(len(g)) if v!=s and v!=g[s][a]])
    return s,a,dst


def _patch(g,lights,r,kind):
    n=len(g)
    for _ in range(1024):
        h=[row[:] for row in g]
        labels=lights[:]
        u,a,v=_route(g,r)
        h[u][a]=v
        changes=[(u,a)]
        if kind=='compound':
            # v is visited immediately after the first redirected edge.
            b=r.randrange(1,4)
            h[v][b]=r.choice([j for j in range(n) if j!=g[v][b]])
            changes.append((v,b))
        if kind=='nested':
            # Incoming routes choose the new node rather than its sibling.
            # Its lamp is unchanged. Only a later action can distinguish them.
            z=r.choice([j for j in range(n) if j!=u])
            b=r.randrange(1,4)
            h[u][a]=h[z][b]=n
            changes.append((z,b))
            clone=g[v][:]
            j=r.randrange(1,4)
            clone[j]=r.choice([q for q in range(n) if lights[q]!=lights[clone[j]]])
            h.append(clone)
            labels.append(lights[v])
        if not _minimal(h,labels) or _shape(g)==_shape(h):
            continue
        if _difference(g,h,labels)<.055:
            continue
        if len(changes)>1:
            # Reject edits with no measurable contribution in the probe horizon.
            visible=True
            for s,a in changes:
                broken=[row[:] for row in h]
                broken[s][a]=g[s][a]
                if _difference(h,broken,labels)<.015:
                    visible=False
                    break
            if not visible:
                continue
        if kind=='compound' and _one_edit(g,h):
            continue
        return h,labels
    raise RuntimeError('no admissible repair')


def device(seed,kind):
    """Return the public source machine and a separate host-only recipient.

    Use distinct seeds for practice and tests. All nonpractice kinds for a
    seed deliberately share the same source. The new state, if any, appends
    to the public state space. It never appears in the source machine.
    """
    if type(seed) is not int or kind not in ('practice','compound','nested','keep','relabel'):
        raise ValueError('invalid seed or kind')
    key='patchbay-v1/'+('practice' if kind=='practice' else 'held')+'/'+str(seed)
    g,y=_base(Random(key+'/source'))
    n=len(g)
    if kind in ('keep','relabel'):
        h=[row[:] for row in g]
        z=y[:] if kind=='keep' else [(i+1)%len(set(y)) for i in y]
    else:
        h,z=_patch(g,y,Random(key+'/change/'+kind),kind)
    r=Random(key+'/interface')
    keys=r.sample(range(4),4)
    lamps=r.sample(range(4),4)
    order=[0,*r.sample(range(1,n),n-1),n]
    ids={i:j for j,i in enumerate(order)}
    def machine(graph,lights):
        seq=order[:len(graph)]
        return dict(graph=[[ids[graph[i][a]] for a in keys] for i in seq],
                    labels=[lamps[lights[i]] for i in seq])
    return machine(g,y),machine(h,z)
