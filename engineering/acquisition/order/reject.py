"""Update prior trust using only prequential predictions, leaving final readouts intact."""
import csv
import json
import time
from pathlib import Path

import numpy as np

from probe import codes, softmax, world
from report import paired
from transfer import predict, run, sample


def sequence(x, y, q, k, reps, seed):
    """Every confidence update consumes a forecast fixed before responses."""
    ll = np.zeros(2)
    states = {}
    for n in (2, 4, 8, 16, 32):
        # Evaluation queries have no role in computing the score of any purchased row.
        future = np.concatenate([x[n:2*n], q]) if n < 32 else q
        d = sample(x[:n], seed+3081, 256)
        keys = codes(np.concatenate([x[:n], future]), d, 'address', n)
        p = np.stack([predict(reps[t], keys, y[:n], k) for t in (0,64)])
        if n in (8, 32):
            states[n] = (softmax(ll)[1], p[:, -len(q):])
        if n < 32:
            ll += np.log(p[:, np.arange(n), y[n:2*n]]).sum(1)
    return states


def one(reps, seed):
    x, y, q, truth, k, _ = world(seed)
    _, yy, _, tt, kk, _ = world(seed, True)
    series = [sequence(x, z, q, c, reps, seed) for z,c in ((y,k), (yy,kk))]
    for i, fam in enumerate(('order','codebook')):
        for n in (8, 32):
            trust, p = series[i][n]
            other = series[1-i][n][0]
            correct = p[:,np.arange(len(q)), (truth,tt)[i]]
            def loss(a):
                return round(float(-np.log((1-a)*correct[0]+a*correct[1]).mean()), 6)
            yield [seed,fam,n,round(float(trust),6),*[loss(a) for a in (0,1,.5,other,trust)]]


def summarize(path):
    with path.open() as f:
        rows = list(csv.DictReader(f,delimiter='\t'))
    assert len(rows)==512 and len({(r['stream'],r['seed'],r['kind'],r['n']) for r in rows})==512
    out = {}
    for n in ('8','32'):
        for fam in ('order','codebook','equal'):
            g = [r for r in rows if r['n']==n and (fam=='equal' or r['kind']==fam)]
            values = {k:np.array([np.mean([float(q[k]) for q in g if int(q['stream'])==s]) for s in range(4)])
                      for k in ('neutral','learned','fixed','crossed','online','trust')}
            out[f'{fam}_{n}'] = dict(
                mean={k:round(float(x.mean()),5) for k,x in values.items()},
                online_gain={k:paired(values[k]-values['online'],3.18245)
                             for k in ('neutral','learned','fixed','crossed')})
    return out


if __name__ == '__main__':
    import sys
    if '--verify' in sys.argv:
        assert summarize(Path("reject.tsv")) == json.loads(Path("reject.json").read_text())['results']
        print('Rejection summary matches')
    else:
        t0=time.process_time()
        with open("reject.tsv","x") as f:
            w=csv.writer(f,delimiter='\t',lineterminator='\n')
            w.writerow(('stream','seed','kind','n','trust','neutral','learned','fixed','crossed','online'))
            for i in range(4):
                base=647293+1000*i
                reps,_=run(base)
                for j in range(32):
                    for row in one(reps, base+500+j):
                        w.writerow([i,*row])
        info = dict(results=summarize(Path("reject.tsv")), cpu_s=round(time.process_time()-t0,3))
        Path("reject.json").write_text(json.dumps(info,indent=2)+'\n')
