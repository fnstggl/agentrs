"""Post hoc only. No contact with solver. Count compatible wiring diagrams."""
import sys,json
from functools import lru_cache
from itertools import permutations
import numpy as np
from .graph import check


@lru_cache(None)
def catalog(kind,privileged):
    if not privileged:
        return np.array(list(permutations(range(12),5 if kind=='both' else 3)),np.int16)
    if kind=='both':
        return np.array([(a,b,c,d+6,c+6) for a,b,c,d in permutations(range(6),4)],np.int16)
    return np.array(list(permutations(range(6),3)),np.int16)+(6 if kind=='command' else 0)


def count(kind,rows,privileged):
    entries=catalog(kind,privileged)
    sizes=[]
    for i,(x,y) in enumerate(rows,1):
        v=(x>>entries)&1
        out=np.where(v[:,1],v[:,2],v[:,0])
        if kind=='both':
            out=np.where(v[:,3],v[:,4],out)
        entries=entries[out==y]
        if i in (8,16,32):
            check(len(entries)>0)
            sizes.append(len(entries))
    return sizes


if __name__=='__main__':
    results={}
    for path in sys.argv[1:]:
        with open(path) as f:
            head,*records,end=map(json.loads,f)
        for rec in records:
            kind=rec['live']['kind']
            if kind in ('keep','invert'):
                continue
            for p in (True,False):
                for buyer in ('live','blind','old'):
                    r=rec[buyer]
                    key=kind+('/host/' if p else '/template/')+buyer
                    rows=r['calls'] if buyer=='old' else r['rows']
                    results.setdefault(key,[]).append(count(kind,rows,p))
    for k,v in list(results.items()):
        x=np.array(v)
        results[k]=dict(unique=(x==1).sum(0).tolist(),median=np.median(x,0).tolist(),counts=v)
    print(json.dumps(results,separators=(',',':')))
