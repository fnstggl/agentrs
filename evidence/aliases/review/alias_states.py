"""Reachable semantic state counts from the rules, independent of graph implementation."""
from collections import Counter,deque
from itertools import product
if __package__:
    from .alias_expect import start,copy,put,KINDS
else:
    from alias_expect import start,copy,put,KINDS


def move(law,state,op):
    g,bits=state
    if len(op)==2:
        i,v=op
        g,mask=put(law,g,i)
        return g,bits|mask if v else bits&~mask
    i,j,t=op
    return copy(law,g,i,j,t),(bits&~(1<<i))|(((bits>>j)&1)<<i)


def states(law):
    initial=(start(law),0)
    costs={initial:0}
    q=deque([initial])
    ops=list(product(range(4),range(2)))+[(i,j,t) for i,j,t in product(range(4),range(4),range(2)) if i!=j]
    while q:
        p=q.popleft()
        for op in ops:
            z=move(law,p,op)
            if z not in costs:
                q.append(z)
                costs[z]=1+costs[p]
    # Every pair distinguishable by zero or one edit then inspection.
    signs={(b,tuple(move(law,(g,b),op)[1] for op in ops[:8])) for g,b in costs}
    if len(costs)!=len(signs):
        raise ValueError('state collision')
    hist=Counter(costs.values())
    return dict(total=len(costs),visible=len({b for g,b in costs}),depth=[hist[h] for h in range(max(hist)+1)],
                at_most_four=sum(n<=4 for n in costs.values()),bits=(len(costs)-1).bit_length())


if __name__=='__main__':
    print({law:states(law) for law in KINDS})
