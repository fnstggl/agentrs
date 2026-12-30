"""Post-hoc oracle bound. The prior below is deliberately privileged."""
from itertools import product
import json,sys
import numpy as np
from .graph import check
from .worlds.rack import device


def ceiling(h,opening):
    base=np.array(device(h,0,'keep')['graph']).T
    sides=[a for a,c in enumerate(base) if len(set(c))==64]
    check(len(sides)==2)
    groups=[]
    for a in sides:
        evolved=[]
        for i in range(6):
            x=(base[a]>>i)&1
            for j in range(6):
                y=(np.arange(64)>>j)&1
                if np.array_equal(x,y):
                    continue
                for b in (y,1-y):
                    for bit in (x&b,x|b,x^b):
                        evolved.append((base[a]&~(1<<i))|(bit<<i))
        check(len(np.unique(evolved,axis=0))==len(evolved)==180)
        s=np.zeros(180,int)
        ids=np.arange(180)
        alt=np.array(evolved)
        replies=np.zeros(180,int)
        for w,_ in opening:
            if any(b in w for b in sides if b!=a):
                continue
            s.fill(0)
            for token in w:
                s=alt[ids,s] if token==a else base[token,s]
            replies=2*replies+(s>>5)
        groups.append(np.unique(replies,return_counts=True)[1])
    check(all(sum(a in w for a in sides)==1 for w,_ in opening))
    cells=np.outer(*groups)
    return dict(bins=int(cells.size),largest=int(cells.max()),
                possible=int(np.minimum(cells,256).sum()),total=int(cells.sum()))


if __name__=='__main__':
    rows=[]
    for file in sys.argv[1:]:
        with open(file) as f:
            head,*data,last=map(json.loads,f)
        for r in data:
            if r['kind']=='double' and r['live']:
                rows.append(dict(h=r['h'],j=r['j'],**ceiling(r['h'],r['words'][:8])))
    print(json.dumps(dict(max_exact=sum(r['possible'] for r in rows)/sum(r['total'] for r in rows),
                          ceilings=rows),indent=1))
