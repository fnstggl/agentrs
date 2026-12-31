"""Read-only synthetic interval checks. No host or search imports."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
import numpy as np
from lab.intervals import build
from rollup.review.rollup_math import arithmetic,check,d01,orientation

ROOT = Path(sys.modules[build.__module__].__file__).resolve().parents[1]
KINDS = ('keep','invert','route','cascade','feedback')
OPS = ('add','sub','min','max')
OPEN = np.zeros((2,8,6),dtype=np.int64)
OPEN[1,-1] = 3
FILES = ('intervals/plan.md','intervals/feasibility.md','intervals/feasibility.py',
         'intervals/host.py','lab/intervals.py','lab/capture.py','lab/rollup.py',
         'lab/graph.py','lab/integer_batch.py','capture/host.py','bookflow/compile.py',
         'rollup/trial.py')


def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(x):
    return sha256(x if type(x) is bytes else canonical(x)).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def equal(x,y,reason):
    check(canonical(x)==canonical(y),reason)


def draw(seed,n,t=8):
    rng = Random(seed)
    return np.array([rng.randrange(7)-3 for _ in range(n*t*6)]).reshape(n,t,6)


def laws(g):
    r = Random(14096350+g)
    nodes = []
    for _ in range(4):
        pool = list(range(6))
        x = []
        for _ in range(3):
            j = r.randrange(len(pool))
            x.append(pool[j])
            pool[j] = pool[-1]
            pool.pop()
        inner,outer = [OPS[r.randrange(4)] for _ in range(2)]
        position = r.randrange(2)
        x[position:position+2] = [[inner,*x[position:position+2]]]
        nodes.append([outer,*x])
    s = (-1)**r.randrange(2)
    return dict(keep=(0,1),invert=(0,-1),route=(1+r.randrange(5),s),
                cascade=([*nodes,-1,2],s),feedback=([*nodes,1,0],s))


def blocks(g):
    dense = np.concatenate((OPEN,draw(14296350+g,30)))
    yield dense
    for x in draw(14396350+g,3,21):
        suffix = np.zeros((14,8,6),dtype=np.int64)
        suffix[:,0] = x[7:]
        suffix[:,1:] = x[:7]
        yield np.concatenate((OPEN,suffix))


def totals(tree,x):
    """Two prefix sums less the prefix before each current interval."""
    if type(tree) is int:
        return x[...,tree]
    g,p,h,q = [arithmetic(z,x).T for z in tree[:4]]
    check(all(abs(z).max()<=9 for z in (g,p,h,q)),'three-leaf bound')
    cumulative = np.array([p,q]).cumsum(axis=1)
    before = cumulative-np.array([p,q])
    offset = np.zeros((2,len(x)),dtype=np.int64)
    readings = np.empty_like(p)
    for t in range(len(p)):
        old = before[:,t]-offset
        left = g[t]-(0 if tree[-2]==-1 else old[tree[-2]])
        begin = left>0
        offset[0,begin] = before[0,t,begin]
        current = cumulative[0,t]-offset[0]
        threshold = (old[0],old[1],current,0)[tree[-1]]
        right = h[t]-threshold
        check(max(abs(left).max(),abs(right).max())<=126,'comparison index')
        begin = right>0
        offset[1,begin] = before[1,t,begin]
        second = cumulative[1,t]-offset[1]
        check(max(abs(current).max(),abs(second).max())<=9*(t+1),'segment sum')
        readings[t] = current-second
    check(np.array_equal(readings[0],p[0]-q[0]),'initial difference')
    check(abs(readings).max()<=18*len(p),'output bound')
    return readings.T


def execute(tree,body,x):
    z = totals(tree,x)
    check(np.array_equal(z,d01(body,x)),'packed graph')
    return z


def measure(x,y):
    a,b = x.tolist(),y.tolist()
    return dict(x=a,y=b,keys=[sha([a[:i],b[:i],row]) for i,row in enumerate(a)])


def compare(x,y):
    check(np.all(x[2:,1:]==x[2,1:]),'common suffix')
    i,j = np.triu_indices(14,1)
    i,j = i+2,j+2
    mismatch = y[i]!=y[j]
    later = mismatch.any(1) & ~mismatch[:,0]
    result = {}
    for key,mask in [('final',mismatch[:,-1]),('masked',later)]:
        witness = []
        if mask.any():
            pos = int(mask.argmax())
            first = [int(i[pos]),int(j[pos])]
            if key=='masked':
                first.append(int(mismatch[pos].argmax()))
            witness.append(first)
        result[key] = [int(mask.sum()),witness]
    return result


def calibrate(z,y):
    head,loss = orientation(z,y)
    check(min(loss)==0,'reference fit')
    return dict(head=head,loss=loss)


def record(g,tree,s,tapes,query,stats):
    raw = build(tree).dump().encode()
    body = json.loads(raw)
    z = execute(tree,body,query)
    truth = s*z
    judge = dict(sign=s,program=sha(raw),nodes=len(body['nodes']),size=len(raw),
                 cells=len(body['initial']),answers=sha(truth.tolist()),
                 reverse=int((truth==0).sum()),wrong=int((truth+1==truth).sum()),
                 maximum=int(abs(truth).max()))
    stats.update(goals=len(truth),goal_ticks=truth.size,programs=1,
                 reverse=judge['reverse'],bytes=len(raw))
    for name in ('maximum','nodes','size','cells'):
        stats[name] = max(stats[name],judge[name])
    base = None
    tests = []
    for j,x in enumerate(tapes if type(tree) is list else tapes[:1]):
        z = execute(tree,body,x)
        y = s*z
        trace = measure(x,y)
        info = calibrate(z,y)
        stats.update(clones=1,resets=len(x),settings=x.size,tokens=x.size//3,replies=y.size)
        if not j:
            base = trace
            judge['base'] = info
            for n in (2,16,32):
                fit = calibrate(z[:n],y[:n])
                stats[f'tie_{n}'] += int(fit['loss'][1]==fit['loss'][0])
                stats[f'wrong_sign_{n}'] += int(fit['head']!=s)
        else:
            stats['tie_block'] += int(info['loss'][1]==info['loss'][0])
            stats['wrong_sign_block'] += int(info['head']!=s)
            pairs = compare(x,y)
            stats.update(pairs=91,final=pairs['final'][0],masked=pairs['masked'][0])
            tests.append(dict(trace,check=info,witness=pairs))
    return dict(dense=base,tests=tests,judge=judge)


def bill(cost):
    check(set(cost)=={'measure','audit','peak'} and type(cost['peak']) is int and
          cost['peak']>0,'bill')
    for name in ('measure','audit'):
        check(len(cost[name])==2 and all(type(x) in (float,int) and 0<=x<float('inf')
                                        for x in cost[name]),'timing')


def review(root):
    folder = root/'visibility'
    equal(read(folder/'key'),{name:sha((ROOT/name).read_bytes()) for name in FILES},'source')
    stats = {k:Counter() for k in KINDS}
    cpu = Counter()
    result,keys = [],[]
    for g in range(16):
        tapes = list(blocks(g))
        query = draw(14196350+g,128,13)
        details = {}
        for kind,(tree,s) in laws(g).items():
            measured,cost = read(folder/f'{g}-{kind}.json')
            expected = record(g,tree,s,tapes,query,stats[kind])
            equal(measured,expected,f'group {g} {kind}')
            bill(cost)
            for key in ('measure','audit'):
                cpu[key] += cost[key][0]
            cpu['peak'] = max(cpu['peak'],cost['peak'])
            keys.append(sha(measured))
            details[kind] = expected
        a,b = [details[k]['dense']['y'] for k in KINDS[3:]]
        check(a[:2]==b[:2],'commissioning mismatch')
        first = next((j+1 for j in range(32) if a[j]!=b[j]),None)
        row = dict(g=g,first=first)
        for k in KINDS[3:]:
            row[k] = {name:sum(t['witness'][name][0] for t in details[k]['tests'])
                      for name in ('final','masked')}
        result.append(row)
    summary = root/'visibility.json'
    equal(read(summary if summary.exists() else ROOT/'intervals/visibility.json'),result,'summary')
    extra = [f"{row['g']}-{k}" for row in result for k in KINDS[3:] if not row[k]['final']]
    totals = {key:sum(c[key] for c in stats.values()) for key in
              ('clones','resets','settings','tokens','replies','pairs','programs','goals','goal_ticks')}
    return dict(records=sha(keys),summary=sha(result),cost=totals,
                recorded={k:round(z,6) for k,z in cpu.items()},by_kind=stats,
                missing_final=extra,first=[r['first'] for r in result],
                missing_masked=[f"{r['g']}-{k}" for r in result for k in KINDS[3:] if not r[k]['masked']])


if __name__=='__main__':
    root = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'intervals/.cache'
    print(canonical(review(root)).decode())
