"""Independent exhaustive signed costs and strict-improvement optimizer."""
from itertools import product
from collections import defaultdict
import numpy as np
if __package__:
    from . import interval_check as v
else:
    import interval_check as v

FUNCS = dict(add=np.add,sub=np.subtract,min=np.minimum,max=np.maximum)
WIRES = list(product((-1,0,1),(-1,0,1,2)))
SMALL = [list(c)+list(pair) for pair in ((-1,2),(1,0)) for c in product(range(6),repeat=4)]


def inventory():
    t = list(range(6))
    pairs = defaultdict(list)
    for size in (2,3):
        partitions = [(range(6),range(6))] if size==2 else [(range(6),range(6,105)),
                                                             (range(6,105),range(6))]
        for a,b in partitions:
            for i,j in product(a,b):
                for op in FUNCS:
                    if op=='sub' or i<=j:
                        pairs[(size,op)].append((len(t),i,j))
                        t.append([op,t[i],t[j]])
    v.check(len(t)==3075,'expression count')
    return t,[(FUNCS[op],*np.array(index).T) for (_,op),index in pairs.items()]


LANGUAGE,OPERATIONS = inventory()


def decode(index):
    return [*(LANGUAGE[j] for j in index[:4]),*index[4:]]


def first(cost):
    loss = cost.min(1)
    j = int(loss.argmin())
    return j,int(loss[j])


def fingerprint(cost):
    return v.sha(cost.astype('<i4',copy=False).tobytes())


def terms(x):
    a = np.empty((3075,len(x),8),dtype=np.int16)
    a[:6] = x.transpose(2,0,1)
    for fn,row,l,r in OPERATIONS:
        a[row] = fn(a[l],a[r])
    return a


def price(matrix,y,indices):
    """All logs and replacements proceed in parallel. No counterfactual writes carry over."""
    ids = np.asarray(indices).T
    g,p,h,q,r,s = ids
    r,s = r[:,None],s[:,None]
    a = b = np.zeros((len(indices),len(y)),np.int16)
    plus = np.zeros_like(a)
    minus = np.zeros_like(a)
    for t,col in enumerate(y.T):
        m = matrix[t]
        reset = m[g]>np.where(r==1,b,np.where(r==0,a,0))
        u = m[p]+(~reset)*a
        cut = np.where(s==2,u,np.where(s==1,b,np.where(s==0,a,0)))
        a,b = u,m[q]+(m[h]<=cut)*b
        plus += abs(a-b-col)
        minus += abs(a-b+col)
    return np.stack((plus.sum(1),minus.sum(1)),axis=1)


def replacements(matrix,y,row,j):
    if j==4:
        return price(matrix,y,[row[:4]+list(w) for w in WIRES])
    r,s = row[4:]
    nodes = [slice(None) if i==j else int(v) for i,v in enumerate(row[:4])]
    count = matrix.shape[1]
    # Shape operations broadcast the three unchanged vectors over the edited axis.
    a = b = np.zeros((count,len(y)),dtype=np.int16)
    plus = np.zeros_like(a)
    minus = np.zeros_like(a)
    for m,want in zip(matrix,y.T,strict=True):
        g,p,h,q = (m[k] for k in nodes)
        u = (g<=(a,b,0)[r])*a+p
        a,b = u,(h<=(a,b,u,0)[s])*b+q
        plus += abs(a-b-want)
        minus += abs(a-b+want)
    return np.stack((plus.sum(1),minus.sum(1)),axis=1)


def solve(values,y,x):
    y = y.astype(np.int16)
    n = len(x)
    matrix = np.ascontiguousarray(values[:,:n].transpose(2,0,1))
    raw = np.column_stack([abs(values[:6,:n]-a*y).sum((1,2)) for a in (1,-1)])
    small = price(matrix,y,SMALL)
    r,cost = first(raw)
    pos,small_cost = first(small)
    win = decode(SMALL[pos]) if small_cost<cost else r
    programs = dict(start=0,raw=r,fixed=win,local=win)
    score = min(cost,small_cost)
    seeds = [SMALL[off+first(small[off:off+1296])[0]] for off in (0,1296)]
    rng = np.random.default_rng(14496350)
    for _ in range(2):
        seeds.append(rng.integers(3075,size=4).tolist()+list(WIRES[rng.integers(12)]))
    records = []
    evaluated = len(SMALL)
    for j,start in enumerate(seeds):
        if not score:
            break
        row = start.copy()
        initial = price(matrix,y,[start])[0]
        evaluated += 1
        error = int(initial.min())
        record = dict(restart=j,start=start,cost=initial.tolist(),moves=[])
        order = [3,1,2,0,4] if j%2 else [1,3,0,2,4]
        for sweep in range(3):
            before_sweep = error
            for site in order:
                if not error:
                    break
                slate = replacements(matrix,y,row,site)
                evaluated += len(slate)
                chosen,best = first(slate)
                before = row.copy()
                v.check(best<=error,'missing incumbent')
                if best<error:
                    error = best
                    if site==4:
                        row[4:] = WIRES[chosen]
                    else:
                        row[site] = chosen
                record['moves'].append(dict(sweep=sweep,site=site,first=chosen,
                                             errors=slate[chosen].tolist(),choices=len(slate),
                                             forecast=fingerprint(slate),before=before,after=row.copy()))
            if error in (0,before_sweep):
                break
        records.append(record)
        if error<score:
            score,programs['local'] = error,decode(row)
    answers = v.totals(programs['local'],x)
    s,e = v.orientation(answers,y)
    v.check(min(e)==score,'optimizer readback')
    return programs,dict(raw=raw.tolist(),fixed=fingerprint(small),best=pos,errors=small[pos].tolist(),
                         ties=int((small.min(1)==small_cost).sum()),terms=len(LANGUAGE),ticks=y.size,
                         starts=records,evaluated=evaluated,raw_count=6,signal_values=y.size*3075,
                         best_paid=score,sign=s,answers=(s*answers).tolist(),lock=v.sha(programs),
                         work_ticks=evaluated*y.size)
