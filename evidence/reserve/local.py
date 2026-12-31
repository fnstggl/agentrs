"""External to the decision maker. Search only local countermodels of two laws."""
from itertools import combinations
from functools import lru_cache
import ctypes as ct
import sys
import numpy as np
from .records import HERE,archive,measure,read,require
from .host import evaluate,world


@lru_cache(1)
def op():
    fn = ct.CDLL(str(HERE/'.cache'/'reserve_local.so')).conflicts
    fn.argtypes = [ct.c_int]*4+[ct.c_void_p]*4
    fn.restype = ct.c_int
    return fn


def score(candidates,kind,sign,inputs):
    jobs,x,y = [np.ascontiguousarray(q,dtype=np.int32) for q in
                (candidates,inputs['x'],inputs['y'])]
    n,t = x.shape
    require(jobs.shape==(len(candidates),24,2) and x.shape==y.shape,'dimensions')
    y = y^sign
    z = np.empty((len(candidates),2),np.int32)
    require(op()(n,t,len(candidates),kind=='fill',jobs.ctypes.data,
                 x.ctypes.data,y.ctypes.data,z.ctypes.data)==0,'conflicts')
    return z


def neighbors(jobs):
    terms = [list(p) for p in combinations(range(10),2) if list(p) not in jobs]
    for i in range(24):
        for edge in terms:
            moved = jobs.copy()
            moved[i] = edge
            yield ['move',i+1,*edge],moved
    for i,j in combinations(range(24),2):
        moved = jobs.copy()
        moved[i],moved[j] = moved[j],moved[i]
        yield ['swap',i+1,j+1],moved


def check(g,k,tape,goals):
    kind,jobs,sign = world(g,k)
    if kind=='single':
        return {}
    names,graphs = zip(*neighbors(jobs))
    require(len(names)==780,'neighborhood')
    paid = score([jobs,*graphs],kind,sign,tape)
    require(paid[0].tolist()==[32*14,0],'true difference')
    possible = np.flatnonzero(paid[1:,0]>=16*14).tolist()
    responses = score([jobs]+[graphs[i] for i in possible],kind,sign,goals)
    require(responses[0].tolist()==[128*24,0],'goal disagreement')
    matches = []
    for i,(first,amount) in zip(possible,responses[1:].tolist(),strict=True):
        matches.append(dict(index=i,edit=names[i],paid=paid[i+1].tolist(),
                            first=divmod(first,24) if amount else None,miss=amount))
    by_prefix = {}
    for n in (16,32):
        rows = [v for v in matches if v['paid'][0]>=14*n]
        conflict = [v for v in rows if v['miss']]
        best = None
        if conflict:
            sample = max(conflict,key=lambda v:v['miss'])
            best = sample['index']
            other = kind,graphs[best],sign
            require([evaluate(other,w) for w in tape['x'][:n]]==tape['y'][:n],'original')
            discrepancies = [(j,m) for j,w in enumerate(goals['x'])
                             for m,z in enumerate(evaluate(other,w)) if z!=goals['y'][j][m]]
            require(len(discrepancies)==sample['miss'] and discrepancies[0]==sample['first'],'goal')
        by_prefix[n] = dict(count=len(rows),conflict=len(conflict),worst=best)
    return dict(matches=matches,by_prefix=by_prefix)


def unit(g,k,tape,goals):
    result,cost = measure(check,g,k,tape,goals)
    return dict(g=g,k=k,sha=tape['sha'],cost=cost,**result)


if __name__=='__main__':
    b = sys.argv[1]
    t,q = read('tapes-'+b),read('goals')
    archive('local-'+b,lambda g,k:unit(g,k,t[g,k],q[g,k]))
