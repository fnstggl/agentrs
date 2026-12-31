"""An open grammar optimizer that scores interventions on actual recurrent state."""
import ctypes as ct
from functools import lru_cache
from itertools import product
import os
import numpy as np
from work.route import canonical,digest
from .context_credit import trees
from .intervals import expression,trace
from .rollup import check,orientation

TERMS = tuple(t for size in (1,2,3) for t in trees(size,0))
WIRES = np.array(list(product((-1,0,1),(-1,0,1,2))),dtype=np.int32)
FIXED = np.array([[*row,*wire] for wire in ((-1,2),(1,0))
                  for row in product(range(6),repeat=4)],dtype=np.int32)


@lru_cache(1)
def native():
    f = ct.CDLL(os.environ['INTERVAL_COST_LIB']).interval_cost
    f.argtypes = [ct.c_int]*3+[ct.c_void_p]*4
    f.restype = ct.c_int
    return f


def decode(row):
    return [*(TERMS[int(i)] for i in row[:4]),int(row[4]),int(row[5])]


def candidates(parent,site):
    check(site in range(5))
    n = len(TERMS) if site<4 else len(WIRES)
    proposed = np.broadcast_to(parent,(n,6)).astype(np.int32,copy=True)
    if site==4:
        proposed[:,4:] = WIRES
    else:
        proposed[:,site] = np.arange(n)
    return proposed


def fingerprint(cost):
    return digest(cost.astype('<i4').tobytes())


def select(cost):
    best = cost.min(1)
    i = int(best.argmin())
    return i,int(best[i])


class Tape:
    def __init__(self,x,y):
        x = np.asarray(x)
        y = np.asarray(y)
        check(x.ndim==3 and x.shape[1:]==(8,6) and 1<=len(x)<=32 and x.dtype.kind=='i')
        check(y.shape==x.shape[:2] and y.dtype.kind=='i' and y.min()>=-144 and y.max()<=144)
        check(x.min()>=-3 and x.max()<=3)
        self.values = np.ascontiguousarray(np.stack([expression(t,x) for t in TERMS]),dtype=np.int16)
        self.target = np.ascontiguousarray(y,dtype=np.int16)
        self.evaluated = 0

    def slate(self,rows):
        rows = np.asarray(rows)
        check(rows.ndim==2 and rows.shape[1]==6 and rows.dtype.kind=='i')
        check(rows.min()>=-1 and rows.max()<len(TERMS))
        ids = np.ascontiguousarray(rows,dtype=np.int32)
        out = np.empty((len(rows),2),dtype=np.int32)
        status = native()(len(TERMS),self.target.size,len(rows),
                          self.values.ctypes.data,self.target.ctypes.data,ids.ctypes.data,out.ctypes.data)
        check(status==0 and out.min()>=0)
        self.evaluated += len(rows)
        return out

    def controls(self):
        costs = np.stack([np.abs(self.target-s*self.values[:6]).sum((1,2)) for s in (1,-1)],1)
        raw,err = select(costs)
        full = self.slate(FIXED)
        best,loss = select(full)
        programs = dict(start=0,raw=raw,fixed=decode(FIXED[best]) if loss<err else raw)
        half = len(full)//2
        seeds = [FIXED[begin+select(full[begin:begin+half])[0]].copy() for begin in (0,half)]
        info = dict(raw=costs.tolist(),fixed=fingerprint(full),best=best,errors=full[best].tolist(),
                    ties=int((full.min(1)==loss).sum()),terms=len(TERMS),ticks=self.target.size)
        return programs,min(err,loss),seeds,info


def improve(tape,initial,restart):
    current = initial.copy()
    start = tape.slate(current[None,:])[0]
    loss = int(start.min())
    record = dict(restart=restart,start=current.tolist(),cost=start.tolist(),moves=[])
    for sweep in range(3):
        previous = loss
        for site in ((3,1,2,0,4) if restart%2 else (1,3,0,2,4)):
            if loss==0:
                break
            proposals = candidates(current,site)
            costs = tape.slate(proposals)
            i,best = select(costs)
            check(best<=loss)
            before = current.tolist()
            if best<loss:
                current = proposals[i].copy()
                loss = best
            record['moves'].append(dict(sweep=sweep,site=site,first=i,errors=costs[i].tolist(),
                    choices=len(proposals),forecast=fingerprint(costs),before=before,after=current.tolist()))
        if loss==0 or loss==previous:
            break
    return current,loss,record


def fit(x,y):
    tape = Tape(x,y)
    programs,loss,seeds,info = tape.controls()
    programs['local'] = programs['fixed']
    rng = np.random.default_rng(14496350)
    for _ in range(2):
        seeds.append(np.array([*rng.integers(len(TERMS),size=4),*WIRES[rng.integers(len(WIRES))]],dtype=np.int32))
    logs = []
    for restart,initial in enumerate(seeds):
        if loss==0:
            break
        row,err,r = improve(tape,initial,restart)
        logs.append(r)
        if err<loss:
            programs['local'],loss = decode(row),err
    winner = trace(programs['local'],x)
    s,costs = orientation(winner,y)
    check(loss==min(costs))
    info.update(starts=logs,evaluated=tape.evaluated,raw_count=6,signal_values=tape.values.size,
                best_paid=loss,sign=s,answers=(s*winner).tolist(),
                lock=digest(canonical(programs)),work_ticks=tape.evaluated*tape.target.size)
    return programs,info
