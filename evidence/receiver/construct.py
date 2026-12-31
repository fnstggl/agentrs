"""Construct the top eight compatible programs from a single paid prefix."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
from random import Random
import resource
import sys
import numpy as np
from aggregate.train import key
from lab.retry_credit import check,infer
from lab.patch_flow import LINEAR,ROUTE,validate
from rollup.practice import now,since
from work.route import canonical,digest,commit_once
from .inquiry import restore,stamp,EXTRA,vector_hash
from .screen import BUYERS,KINDS,code,load,freeze
from .review.solver import Posterior,FIELDS,_model

ALL = BUYERS+EXTRA
NETS = dict(initial=('live',0),hundred=('live',5),thousand=('live',50),live=('live',500),
            single=('single',500),blind=('blind',500),shuffled=('shuffled',500),answer=('answer',500))
ARMS = tuple(NETS)+('equal','random')
OPERATIONS = ('guards','terms','mask_words','side_visits','pair_scores','comparisons','insertions')


@lru_cache(1)
def native():
    lib = ct.CDLL(os.environ['RECEIVER_COMPOSE_LIB'])
    lib.receiver_compose.argtypes = [ct.c_int]+[ct.c_void_p]*6
    lib.receiver_compose.restype = ct.c_int
    return lib


def propose(data,values):
    check(len(values)==225 and all(type(v) is int and abs(v)<=10**12 for v in values))
    inputs = (ct.c_int*(2*len(data)))(*(v for row in data for v in row))
    scores = (ct.c_int64*225)(*values)
    bill = (ct.c_uint64*len(FIELDS))()
    usage = (ct.c_uint64*len(OPERATIONS))()
    total = (ct.c_int64*8)()
    models = (ct.c_int*200)()
    n = native().receiver_compose(len(data),inputs,scores,bill,usage,total,models)
    check(1<=n<=8 and n==min(8,bill[0]))
    pool = [[total[j],_model(models[25*j:25*(j+1)])] for j in range(n)]
    for _,m in pool:
        validate(m)
    check(pool==sorted(pool,key=lambda z:(-z[0],z[1])) and len({canonical(m) for _,m in pool})==n)
    return pool,dict(zip(FIELDS,bill)),dict(zip(OPERATIONS,usage))


def construct(net,arm,x,y):
    check(len(x)==len(y)<=32)
    p = Posterior()
    for w,z in zip(x,y):
        p.append(w,z)
    result = dict(prefix=digest(canonical([x,y])))
    if p.route or all(not v for c,v in p.data):
        result.update(pool=[[0,ROUTE if p.route else LINEAR]],engineering=True)
    else:
        if arm in NETS:
            logits,mode,pred,delta = infer(net,p.data)
            values = [round(float(v)*100000) for v in logits.flatten()]+[round(mode*100000)]
            result['forecast'] = vector_hash(logits,mode,pred,delta)
        elif arm=='random':
            rng = Random(18796350)
            values = [rng.randint(-100000,100000) for _ in range(225)]
        else:
            check(arm=='equal')
            values = [0]*225
        pool,condition,bill = propose(p.data,values)
        result.update(pool=pool,conditioning=condition,work=bill,
                      weights=digest(canonical(values)),engineering=False)
    result['graph'] = freeze(result['pool'][0][1])
    return result


def source(root):
    files = stamp(root)
    for p in ('receiver/construct.py','receiver/compose.cpp','receiver/compose.md'):
        files[p] = digest(Path(p).read_bytes())
    return files


def run(root,buyer):
    check(buyer in ALL)
    t = now()
    src = root/'buy'/buyer
    check(load(src/'key')==(code() if buyer in BUYERS else stamp(root)))
    out = root/'construct'/buyer
    out.mkdir(parents=True,exist_ok=True)
    nets = {a:restore(root,*spec) for a,spec in NETS.items()}
    commit_once(out/'key',canonical(dict(files=source(root),nets={a:key(m) for a,m in nets.items()})))
    if not (out/'setup').exists():
        commit_once(out/'setup',canonical(since(t)))
    for g in range(16):
        for k in KINDS:
            name = f'{g}-{k}.json'
            dest = out/name
            if dest.exists():
                continue
            t = now()
            tape = load(src/name)[0]['tape']
            data,bill = {},{}
            for n in (16,32):
                x,y = tape['x'][:n],tape['y'][:n]
                for a in ARMS:
                    label = f'{a}-{n}'
                    start = now()
                    data[label] = construct(nets.get(a),a,x,y)
                    bill[label] = since(start)
            bill.update(total=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            commit_once(dest,canonical([data,bill]))
        print(buyer,g,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
