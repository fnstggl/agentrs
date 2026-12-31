"""Reconstruct the recorded capture clones and references without host access."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
import numpy as np

from lab.capture import build
from rollup.review.rollup_math import arithmetic,check,d01,orientation

ROOT = Path(sys.modules[build.__module__].__file__).resolve().parents[1]
KINDS = ('keep','invert','route','guard','copy')
OPS = ('add','sub','min','max')


def encode(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def digest(value):
    return sha256(value if type(value) is bytes else encode(value)).hexdigest()


def laws(g):
    r = Random(12274310+g)
    def sample(n):
        # Draw without replacement by moving the final item to the selected slot.
        pool = list(range(6))
        out = []
        for _ in range(n):
            j = r.randrange(len(pool))
            out.append(pool[j])
            pool[j] = pool[-1]
            pool.pop()
        return out
    programs = [[],[]]
    for i in (0,1):
        x = sample(3)
        inner,outer = [OPS[r.randrange(4)] for _ in range(2)]
        pos = r.randrange(2)
        x[pos:pos+2] = [[inner,*x[pos:pos+2]]]
        gate = [outer,*x]
        payload = sample(2)
        value = [OPS[r.randrange(4)],*payload]
        programs[0].append([gate,1-i,value,i])
        programs[1].append([gate,-1,value,1-i])
    s = (-1)**r.randrange(2)
    return dict(keep=(0,1),invert=(0,-1),route=(1+r.randrange(5),s),
                guard=(programs[0],s),copy=(programs[1],s))


def draw(seed,length):
    r = Random(seed)
    return np.array([r.randrange(7)-3 for _ in range(length*6)]).reshape(length,6)


def inputs(g,b):
    seed = (12474310,12574310,12674310,12774310)[b]+g
    x = np.zeros((16,8,6),dtype=np.int64)
    x[1,-1] = 3
    if b==0:
        x[2:] = draw(seed,112).reshape(14,8,6)
    else:
        sequence = draw(seed,14 if b==1 else 21)
        x[2:,0] = sequence[-14:]
        if b>1:
            x[2:,1:] = sequence[:7]
    return x


def observe(kind,tree,x):
    if type(tree) is int:
        return x[...,tree],None,None
    gate,payload = [np.stack([arithmetic(a[pos],x) for a in tree]) for pos in (0,2)]
    check(abs(gate).max()<=9 and abs(payload).max()<=6,'source arithmetic bound')
    state = np.zeros((2,len(x)),dtype=np.int64)
    readings = []
    for t in range(x.shape[1]):
        # Buffer-major recurrence. All misses are computed from the same pre-tick state.
        cutoff,fallback = (state[::-1],state) if kind=='guard' else (0,state[::-1])
        take = gate[:,:,t]>cutoff
        state = np.where(take,payload[:,:,t],fallback)
        if t==0:
            start,write = state.T,take.T
        readings.append(state.max(0))
    return np.column_stack(readings),start,write


def classify(x,y,state,take,common):
    names = ('terminal','delayed','masked')
    result = {k:[0,[]] for k in names}
    isolated = 0
    if not common:
        return result,isolated
    check(np.all(x[2:,1:]==x[2,1:]),'suffix')
    a,b = np.triu_indices(14,1)
    a,b = a+2,b+2
    differences = y[a]!=y[b]
    delay = (~differences[:,0]) & differences.any(axis=1)
    time = differences.argmax(axis=1)
    losing_write = take & (state<state[:,::-1])
    unequal = state[a]!=state[b]
    hidden = unequal & (losing_write[a]|losing_write[b])
    masked = delay & hidden.any(axis=1)
    # Additional restriction for isolating the changed buffer, on the same pairs.
    isolated = int((masked & (unequal.sum(1)==1)).sum())
    for key,mask in zip(names,(differences[:,-1],delay,masked),strict=True):
        count = int(mask.sum())
        if not count:
            continue
        j = int(np.flatnonzero(mask)[0])
        pair = [int(a[j]),int(b[j])]
        record = pair.copy()
        if key!='terminal':
            record.append(int(time[j]))
        if key=='masked':
            record.extend([np.flatnonzero(hidden[j]).tolist(),state[pair].tolist(),take[pair].tolist()])
        result[key] = [count,[record]]
    return result,isolated


def reconstruct(g,kind,law,query,blocks,counters,proofs):
    tree,sign = law
    raw = build(tree).dump().encode()
    body = json.loads(raw)
    def execute(x):
        z,state,take = observe(kind,tree,x)
        check(np.array_equal(d01(body,x),z),'D01 disagreement')
        return z,sign*z,state,take
    _,y,_,_ = execute(query)
    z = dict(tree=tree,sign=sign,goal=digest(y.tolist()),all=int(y.size),
             reverse=int(np.count_nonzero(-y==y)),wrong=int(np.count_nonzero(y+1==y)),
             sha=digest(raw),bytes=len(raw),nodes=len(body['nodes']),cells=len(body['initial']))
    c = counters[kind]
    c.update(goal_ticks=y.size,goal_terminals=len(y),goal_complete=len(y),reverse=z['reverse'],
             programs=1,serialized_bytes=len(raw))
    for field in ('nodes','bytes','cells'):
        c['max_'+field] = max(c['max_'+field],z[field])
    if type(tree) is int:
        return z
    z['tests'] = []
    for b,x in enumerate(blocks):
        values,y,state,take = execute(x)
        pairs,isolated = classify(x,y,state,take,b!=0)
        z['tests'].append(dict(inputs=digest(x.tolist()),y=y.tolist(),pairs=pairs))
        for name,(count,_) in pairs.items():
            proofs[kind][name][g][b] = count
        proofs[kind]['isolated'][g][b] = isolated
        c.update(blocks=1,resets=len(x),settings=x.size,tokens=x.size//3,replies=y.size)
        for n in (2,16):
            if b and n==2:
                continue
            s,err = orientation(values[:n],y[:n])
            check(min(err)==0,'calibration residual')
            c['ties_'+str(n)] += int(err[0]==err[1])
            c['wrong_sign_'+str(n)] += int(s!=sign)
            c['sign_fits_'+str(n)] += 1
    return z


def review(file):
    data = json.loads(file.read_bytes())
    check(len(data)==16,'group count')
    counters = {k:Counter() for k in KINDS}
    proofs = {k:{name:np.zeros((16,4),dtype=int)
                 for name in ('terminal','delayed','masked','isolated')} for k in KINDS[3:]}
    firsts = []
    for g,group in enumerate(data):
        query = draw(12374310+g,128*13).reshape(128,13,6)
        blocks = [inputs(g,b) for b in range(4)]
        cases = {k:reconstruct(g,k,law,query,blocks,counters,proofs) for k,law in laws(g).items()}
        u,v = [cases[k]['tests'][0]['y'] for k in KINDS[3:]]
        check(u[:2]==v[:2],'commissioning mismatch')
        first = next((i+1 for i in range(16) if u[i]!=v[i]),None)
        firsts.append(first)
        check(encode(group)==encode(dict(g=g,cases=cases,first=first)),'group '+str(g))
    pairs = {}
    for k,matrices in proofs.items():
        pairs[k] = {}
        for name,M in matrices.items():
            pairs[k][name] = dict(counts=M.sum(axis=0).tolist(),
                                  no_zero_suffix=np.flatnonzero(M[:,1]==0).tolist(),
                                  no_random_suffix=np.flatnonzero(M[:,2:].sum(1)==0).tolist(),
                                  none=np.flatnonzero(M.sum(1)==0).tolist())
    costs = {field:sum(c[field] for c in counters.values())
             for field in ('blocks','resets','settings','tokens','replies','programs','goal_ticks')}
    costs.update(commissioning=2*costs['blocks'],pairs=2*16*3*91)
    return dict(visibility=digest(data),work=costs,by_law=counters,
                first_dense_disagreement=firsts,matched_pairs=pairs)


if __name__=='__main__':
    archive = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'capture/visibility.json'
    print(json.dumps(review(archive),sort_keys=True,separators=(',',':')))
