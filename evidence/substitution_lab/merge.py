"""Evidence-driven state merging on prefix graphs. No parser knowledge."""
from collections import Counter
from lab.merge_transducer import prefix,fold,predict

def blue(tree,core):
    return sorted({j for i in core for y,j in tree[i].values() if j not in core})

def materialize(tree,core,n):
    G=[]
    for i in core:
        row=[]
        for x in range(n):
            y,j=tree[i].get(x,(0,0))
            row.append((y,core.index(j)))
        G.append(row)
    return G

def evidence(data,n,limit=100000):
    tree=dict(enumerate(prefix(data)))
    core=[0]
    cost=Counter()
    while True:
        seen=blue(tree,core)
        if not seen:break
        best=None
        free=None
        for j in seen:
            feasible=False
            for i in core:
                cost['trials']+=1
                if cost['trials']>limit:
                    cost['censored']=1
                    return None,cost
                before=cost['identifications']
                new=fold(tree,i,j,cost)
                if new is None:
                    cost['rejected']+=1;continue
                feasible=True
                merit=cost['identifications']-before
                if best is None or merit>best[0]:best=(merit,new)
            if not feasible:
                free=j;break
        if free is not None:core.append(free)
        else:
            tree=best[1]
            core=[k for k in core if k in tree]
    g=materialize(tree,core,n)
    if not all(predict(g,w)==list(y) for w,y in data):raise ValueError('lost observation')
    return g,cost
