"""Independent bounded reconstruction of a deterministic four-letter machine.

Only purchase records and a starting graph enter the search. Build a prefix
tree, then solve for a map from its nodes to graph states. Observed suffix
contradictions forbid merges. Unobserved transitions retain their old values.
The search bound is deterministic and can preclude the best assignment.
"""
from collections import defaultdict


def _tree(records):
    tags={}
    for w,y in records:
        w=tuple(w)
        if len(y)!=len(w)+1 or any(a not in range(4) for a in w):
            raise ValueError('invalid word')
        for i,v in enumerate(y):
            if v not in range(4) or tags.setdefault(w[:i],v)!=v:
                raise ValueError('inconsistent trace')
    if not tags:
        raise ValueError('empty trace set')
    words=sorted(tags,key=lambda w:(len(w),w))
    address={w:i for i,w in enumerate(words)}
    edges=[(address[w[:-1]],w[-1]) for w in words[1:]]
    return words,[tags[w] for w in words],edges


def _conflicts(words,labels):
    # For every common suffix, link prefixes yielding different observations.
    observed=defaultdict(lambda:[0]*4)
    address={w:i for i,w in enumerate(words)}
    for w,y in zip(words,labels):
        for i in range(len(w)+1):
            observed[w[i:]][y]|=1<<address[w[:i]]
    bad=[0]*len(words)
    for masks in observed.values():
        all_bits=masks[0]|masks[1]|masks[2]|masks[3]
        for bits in masks:
            forbidden=all_bits^bits
            while bits:
                low=bits&-bits
                bad[low.bit_length()-1]|=forbidden
                bits-=low
    return bad


def _fallback(labels,edges,bill):
    # Greedily identify compatible prefix states with the earliest retained
    # representative. An identification recursively forces successor merges.
    graph=[[-1]*4 for _ in labels]
    for i,(p,a) in enumerate(edges,1):
        graph[p][a]=i
    reps=list(range(len(labels)))
    for i in range(1,len(reps)):
        if reps[i]!=i:
            continue
        for j in range(i):
            if reps[j]!=j or labels[i]!=labels[j]:
                continue
            bill['expansions']+=1
            copy=reps[:]
            trial=graph[:]
            stack=[(i,j)]
            while stack:
                bill['checks']+=1
                u,v=stack.pop()
                while u!=copy[u]:
                    u=copy[u]
                while v!=copy[v]:
                    v=copy[v]
                if u==v:
                    continue
                if labels[u]!=labels[v]:
                    break
                if u<v:
                    u,v=v,u
                copy[u]=v
                trial[v]=trial[v][:]
                for a,x in enumerate(trial[u]):
                    z=trial[v][a]
                    if z==-1:
                        trial[v][a]=x
                    elif x!=-1:
                        stack.append((z,x))
            else:
                reps,graph=copy,trial
                break
    indices={j:i for i,j in enumerate(k for k,v in enumerate(reps) if k==v)}
    def idx(s):
        if s==-1:
            return 0
        while reps[s]!=s:
            s=reps[s]
        return indices[s]
    return [[idx(x) for x in graph[j]] for j in indices]


def solve(base,records,seed):
    """Return transition rows and operation counters. No mutable prior.
    Seed is accepted for interchangeability. Search order is canonical.
    Caller must refit output labels on its own fitting block.
    """
    words,y,edges=_tree(records)
    n=len(base['graph'])
    prior=base['graph']
    bill=dict(nodes=len(y),edges=len(edges),expansions=0,checks=0,
              solutions=0,truncated=0,edits=0,new_states=0,fallback=0)
    # No-op and pure relabel control. Check all reached states, independently
    # of the existing symbols.
    path=[0]
    observed={0:y[0]}
    for i,(p,a) in enumerate(edges,1):
        s=prior[path[p]][a]
        path.append(s)
        bill['checks']+=1
        if observed.setdefault(s,y[i])!=y[i]:
            break
    else:
        bill['solutions']=1
        return [list(row) for row in prior],bill

    bad=_conflicts(words,y)
    capacity=n+2
    state=[0]*len(y)
    assigned=[0]*capacity
    assigned[0]=1
    table=[[-1]*4 for _ in range(capacity)]
    winner=None
    best=10**6
    checks=expansions=0

    def done(size,cost):
        nonlocal best,winner
        bill['solutions']+=1
        graph=[]
        for s,row in enumerate(table[:size]):
            if s<n:
                original=prior[s]
            else:
                # For added states, borrow an outgoing template with the
                # fewest contradictions on the observed transitions.
                def diff(r):
                    return sum(x>=0 and x!=k for x,k in zip(row,r))
                original=min(prior,key=diff)
                cost+=diff(original)
            graph.append([x if x>=0 else k for x,k in zip(row,original)])
        if cost<best:
            best=cost
            winner=graph

    def visit(i,size,cost,bound):
        nonlocal expansions,checks
        if cost>=best or expansions>=4600:
            return
        if i==len(y):
            done(size,cost)
            return
        p,a=edges[i-1]
        s=state[p]
        row=table[s]
        fixed=row[a]
        old=prior[s][a] if s<n else -1
        if fixed>=0:
            options=(fixed,)
        elif old>=0:
            options=(old,*(k for k in range(min(size+1,capacity)) if k!=old))
        else:
            options=range(min(size+1,capacity))
        for k in options:
            checks+=1
            if bad[i]&assigned[k]:
                continue
            # Cost is paid once per graph edge, added state or changed label,
            # rather than once for every trace that happens to visit it.
            score=cost
            if fixed<0 and old>=0 and k!=old:
                score+=4
            if k==size:
                score+=5
            elif k<n and assigned[k]==0 and base['labels'][k]!=y[i]:
                score+=6
            if score>bound or score>=best:
                continue
            expansions+=1
            state[i]=k
            assigned[k]|=1<<i
            row[a]=k
            visit(i+1,size+(k==size),score,bound)
            row[a]=fixed
            assigned[k]^=1<<i
            if expansions>=4600:
                return

    for bound in (4,8,12,16,21,28,40):
        visit(1,n,0,bound)
        if expansions>=4600 or best<=bound:
            break
    bill.update(expansions=expansions,checks=bill['checks']+checks,
                truncated=int(expansions>=4600))
    if winner is None:
        bill['fallback']=1
        winner=_fallback(y,edges,bill)
    bill['edits']=sum(x!=z for row,old in zip(winner,prior) for x,z in zip(row,old))
    bill['new_states']=max(0,len(winner)-n)
    return winner,bill
