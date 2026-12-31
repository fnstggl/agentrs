"""Reachable residual clocks and an exhaustive small check of their distinctions."""
from collections import deque
from functools import lru_cache
import json
import numpy as np
if __package__:
    from .read_world import require,sha
else:
    from read_world import require,sha


@lru_cache(None)
def states(mode):
    require(mode in (2,3))
    rows=[(3,)*4]
    ids={rows[0]:0}
    queue=deque([0])
    words=[[]]
    next_ids=[]
    paid=[]
    while queue:
        i=queue.popleft()
        row=rows[i]
        nxt=[]
        cost=[]
        for v in range(16):
            g,j=divmod(v,4)
            delta=j+1
            charge=int(row[g]+delta>3)
            after=[min(3,a+delta)for a in row]
            if charge or mode==3:after[g]=0
            target=tuple(after)
            if target not in ids:
                ids[target]=len(rows)
                words.append(words[i]+[v])
                queue.append(len(rows))
                rows.append(target)
            nxt.append(ids[target])
            cost.append(charge)
        next_ids.append(nxt)
        paid.append(cost)
    require(len(rows)==(73 if mode==2 else 53))
    require(len(set(map(tuple,paid)))==len(rows),'one-step distinguishability')
    return np.asarray(rows),np.asarray(next_ids),np.asarray(paid),words


def audit():
    summary={}
    for m in (2,3):
        row,nxt,cost,x=states(m)
        summary[m]=dict(states=len(row),longest=max(map(len,x)),checks=nxt.size,
                        sha=sha([row.tolist(),nxt.tolist(),cost.tolist(),x]))
    return summary


if __name__=='__main__':
    print(json.dumps(audit(),sort_keys=True,indent=2))
