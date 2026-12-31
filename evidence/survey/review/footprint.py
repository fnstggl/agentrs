"""Post hoc diagnostic of mandatory ties, based only on paid prefix positions."""
from collections import Counter
import gzip
import json
from pathlib import Path
import math
import numpy as np
if __package__:
    from . import practice_read as rd
else:
    import practice_read as rd


def blind(visible,steps):
    # The Minkowski sum of steps copies of a 3 by 3 square on the torus.
    connected = visible!=0
    for axis in (-2,-1):
        dilation = connected.copy()
        for i in range(1,steps+1):
            dilation |= np.roll(connected,i,axis=axis)
            dilation |= np.roll(connected,-i,axis=axis)
        connected = dilation
    return ~connected


def totals(a,b):
    result = Counter(sites=int(np.count_nonzero(b)))
    for r in (1,3):
        mask = blind(a,r)&(b!=0)
        result[f'forced_ties_{r}'] = int(np.count_nonzero(mask))
        result[f'affected_installations_{r}'] = int(np.count_nonzero(mask.any(axis=(1,2))))
    return result


def summary(c):
    return dict(c,strict_hit_ceiling_3=1-c['forced_ties_3']/c['sites'],
                ce_floor_3=math.log(2)*c['forced_ties_3']/c['sites'])


def verify(folder):
    counts = Counter()
    for group in rd.records(folder,'live'):
        for i,rec in enumerate(group['records']):
            a,b,_,_,_ = rd.reconstruct(rec['experience'],group['group'],i)
            counts.update(totals(a,b))
    extra = json.loads(gzip.decompress((folder/'adequacy.json.gz').read_bytes()))
    a,b,_,_,_ = rd.reconstruct(extra['held'],520,0)
    panel = totals(a,b)
    for row in extra['series']+extra['comparisons']:
        r = row.get('steps',3)
        metric = row['result']
        q = panel[f'forced_ties_{r}']
        rd.check(metric['size']==panel['sites'] and metric['hits']<=metric['size']-q
                 and metric['ce']>=math.log(2)*q/metric['size']-1.e-6,'receptive field limit')
    return dict(training=summary(counts),held=summary(panel))


if __name__=='__main__':
    print(rd.raw(verify(Path('survey'))).decode())
