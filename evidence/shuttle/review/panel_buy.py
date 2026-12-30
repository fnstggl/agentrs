"""Check decisions from the paid prefix and independent forecast arithmetic."""
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
from random import Random
import argparse
import json
import numpy as np
from shuttle.shuttle_sat import solve

if __package__:
    from .panel_check import (BASE, CATEGORIES, digest, menu, rawhash, raw_reply,
                             read_rows, require, same, stream, transition)
else:
    from panel_check import (BASE, CATEGORIES, digest, menu, rawhash, raw_reply,
                             read_rows, require, same, stream, transition)


def all_forecasts(model):
    """Expand a ternary prefix tree from each of the 256 loaded states."""
    table = transition(model)
    state = np.arange(256)
    path = np.zeros(256, dtype=np.uint16)
    for j in range(4):
        state = table[state]
        path = path[...,None] + (((state&1)^model[4])<<j)
    return path.ravel()


@lru_cache(128)
def evidence(rows):
    # Intermediate banks have only hashes, so use the shared generator to
    # reconstruct them. The forecast and purchase arithmetic is separate.
    bank,cost = solve(rows, count=32, budget=50000)
    installed = ('plain',BASE,-1,-1,rows[0][2][0])
    hit = all(raw_reply(installed,u,w)==y for u,w,y in rows)
    if hit and installed not in bank:
        require(not cost['complete'], 'missing compatible installation')
        bank.append(installed)
    require(all(raw_reply(m,u,w)==y for m in bank for u,w,y in rows), 'prefix mismatch')
    n = len(bank)
    report = dict(cost=cost, n=n, base=hit, kinds=Counter(m[0] for m in bank), bank=digest(bank))
    if not bank:
        return (None,dict(report,fallback=True),None)
    predictions = np.stack([all_forecasts(m) for m in bank])
    hist = np.stack([(predictions==v).sum(0) for v in range(16)],axis=1)
    # Every distinct vote pair counts twice in the ordered sampling law.
    gain = (hist*(n-hist)).sum(1)
    high = int(gain.max())
    choice = int(np.flatnonzero(gain==high)[0]) if high else None
    report.update(disagreement=high,forecast=rawhash(predictions.astype('<u2').tobytes()),
                  events=4*predictions.size)
    return choice,report,hist[choice].tolist() if high else bank


def dispute(rows, default):
    index, base, extra = evidence(rows)
    if 'fallback' in base:
        return default,base
    if index is None:
        m,buttons = default
        votes = [0]*16
        for spec in extra:
            reply = raw_reply(spec,m,buttons)
            votes[sum(y<<k for k,y in enumerate(reply))] += 1
    else:
        m,w = divmod(index,81)
        buttons = tuple((w//3**j)%3 for j in reversed(range(4)))
        votes = extra
    return (m,buttons), dict(base,votes=votes)


def replay_dispute(folder):
    seen, checked = [],Counter()
    for group,category in product(range(8),CATEGORIES):
        tape = stream(394320+group,30,4)
        record = json.loads((folder/f'{group}-{category}-dispute-sat.json').read_bytes())[0]
        rows = tuple(read_rows(record))
        for t in range(2,32):
            offer, stats = dispute(rows[:t],tape[t-2])
            same(offer,rows[t][:2],'dispute offer')
            same(stats,record['actions'][t]['forecast'],'dispute forecasts')
            seen.append(digest([offer,stats]))
            checked.update(actions=1,bank=stats['n'],events=stats.get('events',0),
                           conflicts=stats['cost']['conflicts'],
                           incomplete=int(not stats['cost']['complete']))
    return dict(summary=checked,digest=digest(seen))


@lru_cache(1)
def universe():
    from itertools import permutations
    p = np.array(list(permutations(range(8))),dtype=np.uint8)
    f = np.zeros((len(p),256),dtype=np.uint8)
    masks = np.arange(256,dtype=np.uint8)
    for j in range(8):
        f |= (((masks >> p[:,j,None])&1)<<j)
    r = np.empty_like(f)
    r[np.arange(len(f))[:,None],f] = masks
    return p,f,r


def packed(v):
    return int.from_bytes(np.packbits(v,bitorder='little').tobytes(),'little')


@lru_cache(64)
def arc(i,j):
    return packed(universe()[0][:,i]==j)


@lru_cache(4096)
def after(mask, backward, location):
    motion = universe()[1+int(backward)]
    return packed((motion[:,mask]>>location)&1)


def configurations(data):
    from itertools import permutations
    def sources(records):
        return [i for i in range(8) if all((u>>i)&1==y[0] for u,w,y in records)]
    first = [[r for r in data if r[1][0]==b] for b in range(3)]
    available = [sources(v) for v in first]
    for front in product(*available):
        yield 0,-1,-1,front,-1
        for s,t in permutations(range(3),2):
            for j in range(8):
                if bool(j)==bool(front[s]):
                    yield 1,s,t,front,j
    for s,t in product(range(3), range(8)):
        alternatives = available.copy()
        alternatives[s] = sources([a for a in first[s] if (a[0]>>t)&1==0])
        reverse = sources([a for a in first[s] if (a[0]>>t)&1])
        for front in product(*alternatives):
            for j in reverse:
                if bool(j)==bool(front[s]):
                    yield 2,s,t,front,j


def blocks(data, info):
    out = []
    for k,s,t,front,back in configurations(data):
        if info['branches']==4096:
            info['truncated'] = True
            break
        info['branches'] += 1
        allowed = [arc(0,i) for i in front]
        if s >= 0:
            allowed[s] &= arc(back,0)
        for m,(a,b,_,_),labels in data:
            info['cuts'] += 1
            direction = k==2 and a==s and (m>>t)&1
            use = after(m,direction,front[b])
            if s==b:
                if k==1 and t==a:
                    use = after(m,direction,back)
                if k==2:
                    on = after(m,direction,t)
                    use = (use & ~on) | (after(m,direction,back) & on)
            allowed[a] &= use if labels[1] else ~use
            if not allowed[a]:
                break
        else:
            n = allowed[0].bit_count()*allowed[1].bit_count()*allowed[2].bit_count()
            info['pairs_mass'] += n
            out.append((k,s,t,allowed,n))
    info['blocks'] = len(out)
    return out


@lru_cache(2048)
def indices(bits):
    raw = np.frombuffer(bits.to_bytes(5040,'little'),dtype=np.uint8)
    return np.flatnonzero(np.unpackbits(raw,bitorder='little')).astype(np.uint16)


def draw(choices, n):
    stream = np.random.default_rng(500371+n)
    edges = np.cumsum([size*(24,4,1)[k] for k,s,t,allowed,size in choices])
    ix = np.searchsorted(edges,stream.integers(edges[-1],size=2048),side='right')
    models = np.empty((2048,6),dtype=np.int32)
    for slot in sorted(set(ix)):
        k,s,t,allowed,_ = choices[slot]
        rows, = np.where(ix==slot)
        models[rows,:3] = k,s,t
        for x in range(3):
            models[rows,3+x] = stream.choice(indices(allowed[x]),size=len(rows))
    return models


def predict(configs, inputs):
    _, normal, back = universe()
    loads = np.array([u for u,w in inputs],dtype=np.uint8)[:,None]
    words = np.array([w for u,w in inputs])
    mode, s,t = configs[:,:3].T
    mem = np.zeros((len(inputs),len(configs)),dtype=bool)
    packed = np.zeros_like(mem,dtype=np.uint8)
    for i,b in enumerate(words.T):
        table = configs[:,3+b].T
        gate = np.where(mode==1,mem,(loads>>np.maximum(t,0))&1)
        rev = (s==b[:,None]) & (gate!=0)
        loads = np.where(rev,back[table,loads],normal[table,loads])
        mem ^= t==b[:,None]
        packed |= (loads&1)<<i
    return packed


@lru_cache(128)
def adaptive(rows):
    offset = rows[0][2][0]
    data = [(m,w,[y^offset for y in bits]) for m,w,bits in rows[2:]]
    options = menu(rows)
    stats = Counter()
    candidates = blocks(data,stats)
    if not candidates:
        return options[0],stats
    pool = draw(candidates,len(data))
    actual = np.array([sum(y<<i for i,y in enumerate(bits)) for _,_,bits in data])
    guess = predict(pool,[(m,w) for m,w,_ in data])
    mismatch = actual[:,None] ^ guess
    require(np.all((mismatch&3)==0),'first two readings')
    costs = ((mismatch&4)>0).sum(0)+((mismatch&8)>0).sum(0)
    selected = pool[np.argsort(costs,kind='stable')[:64]]
    predictions = predict(selected,options) ^ (offset*15)
    votes = np.stack([(predictions==j).sum(1) for j in range(16)],axis=1)
    gini = (votes*(64-votes)).sum(1)
    which = Random(len(rows)).choice(np.flatnonzero(gini==gini.max()).tolist())
    stats['votes'] = votes[which].tolist()
    stats.update(candidates=len(options),sampled=2048,retained=64,min_misses=int(costs.min()),
                 exact=int((costs==0).sum()),steps=4*(len(data)*2048+len(options)*64))
    return options[which],stats


def replay_adaptive(folder):
    seen, checked = [],Counter()
    for group,category in product(range(8),CATEGORIES):
        record = json.loads((folder/f'{group}-{category}-adaptive-sat.json').read_bytes())[0]
        rows = tuple(read_rows(record))
        for t in range(11,32):
            offer, stats = adaptive(rows[:t])
            same(offer,rows[t][:2],'adaptive offer')
            same(stats,record['actions'][t]['forecast'],'adaptive forecasts')
            seen.append(digest([offer,stats]))
            checked.update(actions=1,none_exact=int(not stats['exact']),steps=stats['steps'],
                           truncated=int(stats['truncated']))
    return dict(summary=checked,digest=digest(seen))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pilot',type=Path)
    a = parser.parse_args()
    print(json.dumps(dict(dispute=replay_dispute(a.pilot),adaptive=replay_adaptive(a.pilot)),
                     sort_keys=True, indent=2))
