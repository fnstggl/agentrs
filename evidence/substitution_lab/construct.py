"""Plan from executable rivals. No host calls or validation labels."""
from collections import Counter
from time import process_time_ns as clock
from lab.merge_transducer import predict

def split(labels,bits,weights):
    ids={}
    mass=Counter()
    result=[]
    for old,y,w in zip(labels,bits,weights,strict=True):
        pair=old,y
        k=ids.setdefault(pair,len(ids))
        result.append(k)
        mass[k]+=w
    return tuple(result),sum(t*t for t in mass.values())

def design(tables,weights,length,width=256):
    t=clock()
    n=len(tables)
    if not n or n!=len(weights) or min(weights)<=0 or width<1 or length<1:raise ValueError('invalid planning input')
    m=len(tables[0][0])
    if not all(len(row)==m for g in tables for row in g):raise ValueError('alphabet')
    zero=(0,)*n
    total=sum(weights)**2
    beam=[(total,(),zero,zero)]
    costs=Counter();trace=[]
    for d in range(length):
        children={}
        for penalty,prefix,states,groups in beam:
            for a in range(m):
                costs['expanded']+=1
                bits,dest=zip(*(g[j][a] for j,g in zip(states,tables,strict=True)))
                costs['transitions']+=n
                label,c=split(groups,bits,weights)
                key=dest,label
                w=prefix+(a,)
                if key not in children or children[key][1]>w:
                    children[key]=(c,w,dest,label)
        costs['duplicates']+=len(beam)*m-len(children)
        costs['trimmed']+=max(0,len(children)-width)
        beam=sorted(children.values())[:width]
        c,w,_,classes=beam[0]
        trace.append(dict(distinct=len(children),groups=len(set(classes)),value=total-c))
    forecasts=[predict(g,w) for g in tables]
    amounts=Counter()
    for y,v in zip(forecasts,weights):amounts[tuple(y)]+=v
    assert sum(v**2 for v in amounts.values())==c
    return dict(word=w,predictions=forecasts,utility=total-c,possible=total-sum(w*w for w in weights),
                mass=sum(weights),trace=trace,counts=costs,elapsed=clock()-t)
