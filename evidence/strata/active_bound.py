"""Prediction bounds conditional on a paid 16-row transcript, without a path genie."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

if __package__:
    from .conditional import assess, column, load, outward, reading, record
else:
    from conditional import assess, column, load, outward, reading, record


def weight(mask, length=16):
    """Count all ordered pairs of clipped proposal strings giving a union."""
    front = Counter({(a,b):1 for a,b in product(range(12),repeat=2)
                     if column(a,b) == mask & 4095})
    for x in range(1,length):
        target = mask >> (12*x) & 4095
        nxt = Counter()
        for (a,b), mass in front.items():
            for u,v in product((-1,0,1),repeat=2):
                c = max(0,min(11,a+u))
                d = max(0,min(11,b+v))
                if column(c,d) == target:
                    nxt[c,d] += mass
        front = nxt
    return sum(front.values())


def posterior(stats, rows):
    assert stats['complete'] is True and stats['count'] > 0
    assert stats['count'] == len(stats['witnesses']) == len(stats['weights'])
    found = {}
    for graph, mass in zip(stats['witnesses'], stats['weights'], strict=True):
        a,b,s = graph
        assert type(s) is int and s in (0,1) and type(mass) is int and mass > 0
        assert all(len(p)==16 and all(type(i) is int and 0<=i<12 for i in p)
                   and all(abs(i-j)<=1 for i,j in zip(p,p[1:])) for p in (a,b))
        mask = sum(column(u,v) << (12*x) for x,(u,v) in enumerate(zip(a,b)))
        assert (mask,s) not in found
        assert weight(mask)==mass
        assert all(reading(mask,s,q)==y for q,y in rows)
        found[mask,s]=mass
    counts = [sum(k==s for _,k in found) for s in (0,1)]
    assert stats['by_mode']==counts
    for s, log in enumerate(stats['modes']):
        assert log['mode']==s and log['complete'] is True and log['count']==counts[s]
        assert any(not v['stop'] and v['count']==counts[s] for v in log['native']) or (
            counts[s]==0 and log['sat']['status']=='unsat')
    assert len(stats['modes'])==2
    return found


def run(root):
    unique = {}
    summaries = []
    by = defaultdict(list)
    for h in range(8):
        for label in ('dose','recovery'):
            rows, late, reversed_head = load(root,h,label,'active')
            assert not reversed_head
            old = sum(column(5,5) << (12*x) for x in range(16))
            assert any(reading(old,0,w) != y for w,y in rows)
            prefix = json.dumps(rows, sort_keys=True, separators=(',',':')).encode()
            fit = record(root,h,label,'active',exact=True)['fits']['16']
            assert fit['head']==0 and fit['paid']==sha256(prefix).hexdigest()
            post = posterior(fit['stats'], rows)
            # A repeat of the same information has the same posterior,
            # regardless of group, latent label or subsequent schedule.
            assert unique.setdefault(prefix, post)==post
            summary, bounds = assess(post, late)
            summaries.append(dict(h=h, label=label, prefix=fit['paid'], **summary,
                                  bounds=outward(bounds)))
            by['active'].append(bounds)
            by[label].append(bounds)
    means = {k:outward([sum(col)/len(v) for col in zip(*v)]) for k,v in sorted(by.items())}
    return dict(order=['early_lo','early_hi','late_lo','late_hi','possible_gain_lo','possible_gain_hi'],
                prefixes=len(unique), means=means, rows=summaries)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('run with assertions enabled')
    root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
    print(json.dumps(run(root),sort_keys=True,separators=(',',':')))
