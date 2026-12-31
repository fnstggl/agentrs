"""Clean prefix equivalence and state requirements, with every legal block."""
from collections import deque
import json
import numpy as np
if __package__:
    from .read_world import binary,gap_matrix,require,scalar,sha,validate
else:
    from read_world import binary,gap_matrix,require,scalar,sha,validate


def transitions(s):
    labels=validate(s)
    count=4 if s[0]>=2 else 1
    gaps=gap_matrix(binary(s))
    blocks=np.arange(224)
    key=blocks//8
    h=1+blocks%8
    roster=[(0,0)]+[(u,c)for u in range(1,13)for c in range(count)]
    to=[]
    result=[]
    for u,c in roster:
        old=np.flatnonzero(labels==c)[0]
        possible=u+h+4*(gaps[old,key] if u else 0)
        event=possible>12
        lines=np.where(event,h,possible)
        source=np.where(event|(u==0)|(s[0]!=3),labels[key],c)
        to.append(1+count*(lines-1)+source)
        result.append(event)
    return np.array(roster),np.array(to),np.asarray(result,'i8')


def residuals(s):
    states,nxt,out=transitions(s)
    seen={0:[]}
    search=deque([0])
    while search:
        u=search.popleft()
        for q,v in enumerate(nxt[u].tolist()):
            if v not in seen:
                seen[v]=seen[u]+[q]
                search.append(v)
    require(len(seen)==len(states))
    for i,w in seen.items():
        require(scalar(s,w)==[0]*len(w))
    cls=np.zeros(len(states),int)
    sizes=[]
    while True:
        rows=np.column_stack((out,cls[nxt]))
        _,labels=np.unique(rows,axis=0,return_inverse=True)
        size=len(np.unique(labels))
        if size==len(np.unique(cls)):break
        sizes.append(size)
        cls=labels
    require(size==(46 if s[0]>=2 else 13))
    if s[0]>=2:
        full=states[:,0]==12
        require(len(np.unique(cls[full]))==1)
    return dict(reachable=len(states),refinement=sizes,minimal=size,sha=sha([seen,nxt.tolist(),out.tolist()]))


if __name__=='__main__':
    example=[list(range(j,j+7))for j in range(0,28,7)]
    rules=([[0,0,[]],[1,1,[]],[2,0,example],[3,0,example]])
    print(json.dumps([residuals(s)for s in rules],sort_keys=True,indent=2))
