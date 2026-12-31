"""Recompute each logged bank's paid scores, deduplication and proxy objective."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np

if __package__:
    from . import read_phrases as r
else:
    import read_phrases as r


@lru_cache(None)
def synthetic():
    rng = np.random.Generator(np.random.PCG64(991047))
    x = rng.integers(1,25,(64,44))
    for j in range(32,64):
        selected = rng.choice(np.arange(1,25),size=8,replace=False)
        x[j] = selected[rng.integers(8,size=44)]
    return x


def decode(bank):
    modes, costs, masks = zip(*bank)
    r.require(set(modes)<={0,1} and all(type(v) is int and v>=0 for v in costs),'bank headings')
    r.require(all(len(s)==144 and s==s.lower() for s in masks),'matrix encoding')
    packed = np.frombuffer(bytes.fromhex(''.join(masks)),np.uint8).reshape(-1,24,3)
    values = np.unpackbits(packed[:,:,::-1],axis=2,bitorder='little')
    r.require((values.sum(2)==12).all(),'balanced')
    t = np.zeros((len(bank),25,25),bool)
    t[:,1:,1:] = values
    return np.asarray(modes),t,np.asarray(costs)


def predict(laws, tables, inputs):
    outputs = np.empty((len(laws),len(inputs)*len(inputs[0])),np.int8)
    for b, name in enumerate(('suffix','optimal')):
        mask = laws == b
        if mask.any():
            outputs[mask] = r.alias.fast(name,tables[mask],inputs)
    return outputs


def agreement(z):
    # For each prefix position, look up the multiplicity of its predicted symbol.
    positions = np.arange(z.shape[1])
    weights = np.zeros((5,len(positions)),int)
    for v in (1,2,3,4):
        weights[v] = (z==v).sum(axis=0)
    return weights[z,positions].sum(1).tolist()


def verify(entry, method, x, y, stats):
    stats['fits'] += 1
    r.require(entry['prefix']==r.sig([x,y]),'bank commitment')
    if 'control' in entry:
        r.require(np.array_equal(r.predict(entry['control'],x),np.abs(y)), 'control')
        stats['controls'] += 1
        return
    bank = entry['bank']
    laws,tables,claimed = decode(bank)
    vals = predict(laws,tables,x)
    loss = (vals != np.abs(y).reshape(1,-1)).sum(1)
    r.require(np.array_equal(loss,claimed),'every paid score')
    first = int(np.argmin(loss))
    r.require(entry['first']==first and entry['errors']==int(loss[first]),'first minimum')
    seen = {}
    for i,(law,_,record) in enumerate(bank):
        seen.setdefault((law,record), i)
    pool = [i for i in seen.values() if loss[i] == loss[first]]
    dup = len(bank)-len(seen)
    r.require(pool == entry['pool'] and dup == entry['duplicates'],'unique candidates')
    z = predict(laws[pool],tables[pool],synthetic())
    values = agreement(z)
    r.require(values==entry['agreement'] and z.size==entry['proxy_frames'],'projection')
    chosen = pool[values.index(max(values))]
    r.require(entry['pick']==chosen,'first maximal agreement')
    stats['candidates'] += len(bank)
    stats['paid_positions'] += vals.size
    stats['proxy_positions'] += z.size
    stats['duplicates'] += dup
    stats['proxy_candidates'] += len(pool)
    stats['project_changed'] += int(first!=chosen)
    stats['zero_loss'] += int(loss[first]==0)
    count = 256 if method == 'deep' else 64
    grouped = method in ('deep','group')
    r.require(set(entry['modes'])=={'optimal' if h else 'suffix' for h in laws}, 'policy membership')
    for mode,info in entry['modes'].items():
        ix = laws==int(mode=='optimal')
        r.require(ix.sum()==count and info['consistent']==int((loss[ix]==0).sum()),'population')
        r.require(info['partition_tests']==(count*3*15*35 if grouped else 0) and
                  (info['partition'] is not None)==grouped,'split count')
        n = info['predicates']
        before,after,checks,attempts,accepted,uphill = info['bill']
        r.require(0<=after<=before<=n*count and checks>=n*count
                  and 0<=uphill<=accepted<=min(attempts,80*count),'repair bounds')
        if method == 'random':
            r.require(before==after and checks==n*count and attempts==0, 'no search')
        stats['partition_tests'] += info['partition_tests']
        for tag,value in zip(('start_residual','end_residual','checks','proposals','moves','uphill'),info['bill']):
            stats[tag] += value


def audit(root, buyers):
    locks, details = {}, {}
    for buyer in buyers:
        tapes = r.load(root,'tapes-'+buyer,locks)
        details[buyer] = {}
        for m in r.BANKS:
            stats = Counter()
            for t,st in zip(tapes,r.load(root,m+'-'+buyer,locks)):
                for cap in (16,32):
                    verify(st['log'][str(cap)],m,t['x'][:cap],t['y'][:cap],stats)
            details[buyer][m] = stats
    total = sum((v for a in details.values() for v in a.values()),Counter())
    return dict(inputs=locks,totals=total,work=details)


if __name__ == '__main__':
    print(r.raw(audit(Path('phrases'),sys.argv[1:] or r.BUYERS)).decode())
