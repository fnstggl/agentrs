"""Minimum arithmetic distance to a program fitting paid data. No goal access."""
import ctypes as ct
from collections import defaultdict
from functools import lru_cache
import os
from pathlib import Path
import resource
import sys
import numpy as np
from lab.paired_edits import signals,TERMS,WIRES
from lab.interval_fit import decode
from lab.intervals import trace
from lab.rollup import check
from rollup.practice import now,since
from work.route import digest,canonical,commit_once
from .trial import load,DESIGNS,KINDS


@lru_cache(1)
def kernel():
    f = ct.CDLL(os.environ['INTERVAL_DISTANCE_LIB']).interval_distance
    f.argtypes = [ct.c_int]*3+[ct.c_void_p]*6
    f.restype = ct.c_int
    return f


def shortest(values,y,parent):
    check(values.ndim==3 and 1<=len(values)<=len(TERMS) and values.shape[-1]==8)
    check(y.shape==values.shape[1:] and 1<=len(y)<=32 and np.issubdtype(y.dtype,np.signedinteger))
    check(y.min()>=-144 and y.max()<=144 and values.dtype==np.int16)
    check(all(0<=i<len(values) for i in parent[:4]))
    bucket = {}
    slots = np.array([bucket.setdefault(v.tobytes(),i) for i,v in enumerate(values)])
    unique = np.array(list(bucket.values()))
    idx = np.searchsorted(unique,slots)
    check(np.array_equal(unique[idx],slots))
    v = values[unique]
    first = defaultdict(list)
    for i,x in enumerate(v[:,:,0]):
        first[x.tobytes()].append(i)
    d = np.ascontiguousarray(y,dtype=np.int16)
    matches = []
    for sign in (1,-1):
        for p,q in enumerate(v[:,:,0]-sign*d[:,0]):
            for b in first.get(q.tobytes(),()):
                matches.append((p,b,sign))
    origin = np.array([idx[i] for i in parent[:4]],dtype=np.int32)
    matches.sort(key=lambda t:(t[0]!=origin[1])+(int(t[1]!=origin[3])))
    pairs = np.array(matches,dtype=np.int32)
    answers = np.empty((len(WIRES),6),dtype=np.int32)
    work = np.empty(5,dtype=np.int64)
    check(v.flags.c_contiguous and len(WIRES)==12)
    ok = kernel()(len(v),y.size,len(matches),v.ctypes.data,d.ctypes.data,pairs.ctypes.data,
                  origin.ctypes.data,answers.ctypes.data,work.ctypes.data)
    check(ok==0 and work[0]+work[1]==len(v)*12*len(matches))
    choices = []
    for wire,(dist,g,p,h,q,sign) in zip(WIRES,answers,strict=True):
        if dist==5:
            choices.append(None)
            continue
        ids = [parent[j] if origin[j]==u else int(unique[u]) for j,u in enumerate((g,p,h,q))]
        check(sum(i!=j for i,j in zip(ids,parent[:4]))==dist and sign in (-1,1))
        choices.append(dict(cost=int(dist),edit=[*ids,*wire.tolist()],sign=int(sign)))
    return dict(width=len(v),pairs=len(matches),attempts=digest(pairs.astype('<i4').tobytes()),
                work=work.tolist(),witness=choices)


def inspect(tape,lock,n):
    x = tape['x'][:n]
    y = np.array(tape['y'][:n])
    check(digest(canonical([x,y.tolist()]))==lock['prefix'])
    if lock['loss']==0:
        z = trace(lock['parent']['tree'],x)
        check(np.array_equal(z,y) or np.array_equal(-z,y))
        return dict(exact=True)
    parent = lock['record']['p']
    check(decode(parent)==lock['parent']['tree'])
    ans = shortest(signals(x,len(TERMS)),y,parent)
    start = WIRES.tolist().index(parent[4:])
    ans['original'] = start
    for a in ans['witness']:
        if a is not None:
            check(np.array_equal(a['sign']*trace(decode(a['edit']),x),y))
    check(any(a is not None for a in ans['witness']))
    if lock['actions']['single']['paid']==0:
        check(ans['witness'][start]['cost']==1)
    return ans


def run(root,dest):
    paths = ('intervals/distance.py','intervals/distance.md','intervals/distance.cpp',
             'lab/paired_edits.py','lab/interval_fit.py','intervals/choices.json','intervals/archive.json')
    dest.mkdir(exist_ok=True,parents=True)
    commit_once(dest/'key',canonical({p:digest(Path(p).read_bytes()) for p in paths}))
    for buyer in DESIGNS:
        for g in range(16):
            path = dest/f'{buyer}-{g}.json'
            if path.exists():
                continue
            t = now()
            data = {}
            for k in KINDS:
                name = f'{g}-{k}.json'
                tape = load(root/'fit'/buyer/name)[0]['tape']
                locks = load(root/'paired/pick'/buyer/name)[0]
                data[k] = {n:inspect(tape,b,int(n)) for n,b in locks.items()}
            commit_once(path,canonical([data,dict(elapsed=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)]))
            print(buyer,g,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
