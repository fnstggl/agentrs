"""Offer complete legal words conditioned on public replies and commit forecasts first."""
from random import Random
from functools import lru_cache
import numpy as np
from .constraints import aligned,infer,compact
from .records import digest,canonical,require
from .port import OPEN


@lru_cache(1)
def tour():
    out = [list(range(1,25)) for _ in range(24)]
    r = Random(441106)
    for v in out:
        r.shuffle(v)
    path,stack = [],[1]
    while stack:
        row = out[stack[-1]-1]
        if row:
            stack.append(row.pop())
        else:
            path.append(stack.pop())
    ring = path[::-1][:-1]
    require(len(ring)==576 and len(set(zip(ring,ring[1:]+ring[:1])))==576,'ordered pairs')
    return tuple(ring)


def separate(pairs):
    return [z for a,b in pairs for z in (a,b,0)]+[0]


@lru_cache(1)
def orders():
    r = Random(441105)
    uniform = [[r.randrange(1,25) for _ in range(28)] for j in range(30)]
    ring = tour()
    paths = [[ring[(27*j+i)%576] for i in range(28)] for j in range(30)]
    pairs = [(i,j) for i in range(1,25) for j in range(1,25)]
    Random(441107).shuffle(pairs)
    private = [separate(pairs[9*j:9*j+9]) for j in range(30)]
    return dict(uniform=uniform,tour=paths,isolate=private)


def particles(r,states,count=48):
    hypotheses,kind = [],[]
    for k,state in states.items():
        fixed = state['fixed']
        draws = r.random((count//len(states),24,24))+np.where(fixed<0,0,4*fixed-2)
        z = np.zeros((len(draws),25,25),np.int16)
        z[:,1:,1:] = np.argsort(np.argsort(draws,axis=-1),axis=-1)>=12
        known = fixed>=0
        require(np.all(z[:,1:,1:][:,known]==fixed[known]),"violated unary restriction")
        hypotheses.append(z)
        kind.extend([k=='optimal']*len(draws))
    return np.concatenate(hypotheses),np.array(kind)[:,None]


def reply(samples,is_min,choices):
    ix = np.arange(len(samples))[:,None]
    prior = 0
    pair = False
    latest = older = 0
    values = []
    for curr in choices.T:
        now = samples[ix,prior,curr]
        change = np.where(now,5-latest,4)
        triple = 8-older-latest
        change = np.where((pair & samples[ix,curr,prior]) & (~is_min | (triple<change)),triple,change)
        values.append(change)
        pair,prior,older,latest = now,curr,latest,change
    return np.stack(values,2)


def offer(r,free,x):
    # Random tie breaks among paths that cover directed, uncertain adjacent tests.
    seen = np.zeros((25,25),int)
    a = np.asarray(x)
    np.add.at(seen,(a[:,:-1],a[:,1:]),1)
    score = free*2+1/(seen[1:,1:]+1)
    out = []
    for _ in range(6):
        ids = (score+.5*r.random((24,24))).ravel().argsort()[-9:]
        out.append(separate([(int(i//24+1),int(i%24+1)) for i in ids]))
    greed = np.broadcast_to(score,(36,24,24)).copy()
    i = np.arange(len(greed))
    last = r.integers(0,24,len(greed))
    path = [last]
    for j in range(27):
        nxt = np.argmax(greed[i,last]+1.6*r.random((len(greed),24)),axis=1)
        greed[i,last,nxt] = -4
        path.append(nxt)
        last = nxt
    out.extend((np.stack(path,1)+1).tolist())
    for _ in range(6):
        pairs = np.argsort((score+2*r.random((24,24))).ravel())[-7:]
        out.append([z for i in pairs for z in [int(i//24+1),int(i%24+1)]*2])
    return np.asarray(out)


def resolve(x,y):
    n = len(x)
    if n==2:
        return [g for g in range(1,8) for _ in range(4)],dict(rule='repeat')
    if n==3:
        return list(range(1,25))+[1,2,1,2],dict(rule='scan')
    a,d = aligned(x,y)
    states = infer(a,d)
    base = compact(a,d)
    if not states:
        require(base is not None,'no supported law')
        return orders()['tour'][n-2].copy(),dict(rule='control',prediction=base)
    rng = np.random.default_rng(890210+n)
    mats,minimize = particles(rng,states)
    free = np.mean([q['fixed']<0 for q in states.values()],0)
    words = offer(rng,free,x)
    pred = reply(mats,minimize,words)
    # Disagreement on next prices across balanced completions of known entries.
    require(1<=pred.min()<=pred.max()<=4,'quote range')
    hist = np.stack([(pred==i).sum(0) for i in (1,2,3,4)],axis=-1)
    scores = (len(mats)**2-(hist**2).sum(2)).sum(1)
    j = int(scores.argmax())
    return words[j].tolist(), dict(rule='split',known={k:v['seen'] for k,v in states.items()},
          choice=j,prices=hist[j].tolist(),scores=scores.tolist(),offers=len(words),samples=len(mats),
          menu=digest(canonical(words.tolist())),outcomes=digest(pred.astype(np.int8).tobytes()))
