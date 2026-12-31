"""Recompute forbidden quartets and count disjoint column losses."""
import ctypes as ct
from itertools import combinations
import json,math,resource,sys,time
import numpy as np
from work.route import canonical,digest
from lab.graph import check
from .rank import domain,read,valid


def library(path):
    fn = ct.CDLL(path).evaluate
    fn.argtypes = [np.ctypeslib.ndpointer(np.int64,flags='C_CONTIGUOUS'),ct.c_int,
                   np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')]
    fn.restype = ct.c_int
    return fn


def block(fn,arr):
    n = arr.shape[1]
    check(n in (8,16) and arr.shape==(4,n))
    ok = np.empty(math.comb(n,4),np.int32)
    subset = fn(np.ascontiguousarray(arr),n,ok)
    check(0<=subset<1<<n)
    mask = int.from_bytes(np.packbits(ok,bitorder='little').tobytes(),'little')
    return mask,subset


def tests(fn):
    rng = np.random.default_rng(812)
    for n in (8,16):
        ix = np.array(list(combinations(range(n),4)))
        labels = np.sum(1<<ix,axis=1)
        for trial in range(8):
            x = rng.integers(20,48,(4,n))
            if trial==0:
                x[3] = x[2]
            flags = valid(x[:,ix].transpose(1,0,2),2)
            mask,got = block(fn,x)
            check(mask==sum(1<<i for i,b in enumerate(flags) if b))
            # Independently eliminate each forbidden superset.
            remain = np.arange(1<<n)
            for h in labels[flags]:
                remain = remain[(remain&h)!=h]
            check(got==max(remain.tolist(),key=int.bit_count))
            if trial==0:
                check(got==(1<<n)-1)


def run(fn):
    tests(fn)
    summary = []
    for row in read():
        g,k = row['key'],row['kind']
        tap,y,z = domain(g,k)
        check(list(tap)==row['prefix'] and digest(canonical(y.tolist()))==row['truth'])
        cases = {}
        for n in (8,16):
            blocks = []
            loss = 0
            for pair,_ in row['pairs']:
                a = np.vstack([z,y[pair]])
                for i in range(0,128,n):
                    mask,sub = block(fn,a[:,i:i+n])
                    loss += n-sub.bit_count()
                    blocks.append([format(mask,'x'),sub])
            cases[n] = dict(loss=loss,passing=sum(int(x,16).bit_count() for x,t in blocks),
                            subsets=[s for m,s in blocks],masks=digest(canonical([m for m,t in blocks])))
        check(cases[16]['loss']>=cases[8]['loss'])
        summary.append(dict(key=g,kind=k,counts=cases))
    return summary


if __name__=='__main__':
    start = time.process_time()
    print(canonical(run(library(sys.argv[1]))).decode())
    print(time.process_time()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,file=sys.stderr)
