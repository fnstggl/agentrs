"""Exact distinguishing probes between deterministic terminal-output graphs."""
from collections import deque

def separate(left,right,nonempty=True):
    """Return a shortest distinguishing word or None if the models agree."""
    a,x=left
    b,y=right
    # Validate a terminal before eliminating revisits. This handles nonempty
    # loops into the initial state as well as a differing empty response.
    if not nonempty and x[0]!=y[0]: return ()
    seen={(0,0)}
    queue=deque([(0,0,())])
    while queue:
        i,j,w=queue.popleft()
        for s,(r,t) in enumerate(zip(a[i],b[j],strict=True)):
            if x[r]!=y[t]: return w+(s,)
            if (r,t) not in seen:
                seen.add((r,t))
                queue.append((r,t,w+(s,)))
    return None
