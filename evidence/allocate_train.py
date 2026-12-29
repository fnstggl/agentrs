"""Offline policy training uses only the two earlier development panels."""
from pathlib import Path
import json
import numpy as np
from swm2.v3gpu.allocate import Allocator, heuristics, ranking

BASE = Path(__file__).parent


def panel(files, arm):
    cases = [json.loads(line) for f in files for line in f.read_text().splitlines()]
    assert [h['i'] for h in cases] == list(range(16))
    data = [[q[arm] for q in h['rows']] for h in cases]
    for row in data:
        assert len(row)==4
        for q in row:
            assert len(set(q['ids']))==4 and q['fits']==284192 and len(q['loss'])==5
    view = np.array([[q['trace'][0]+q['trace'][1][:2] for q in row] for row in data])
    loss = np.array([[q['loss'] for q in row] for row in data])
    assert view.shape==(16,4,5) and np.isfinite(loss).all()
    return view,loss[:,:,1]-loss[:,:,4],loss


def dev():
    a = panel(sorted(BASE.glob('repair_?.jsonl')), 'active')
    b = panel(sorted(BASE.glob('fresh_?.jsonl')), 'repair')
    return [np.concatenate((x,y)) for x,y in zip(a,b)]


def choose():
    X,Y,L = dev()
    validation = {}
    for penalty in [0.5, 5., 50., 500.]:
        values = []
        for i in range(len(X)):
            m = np.arange(len(X))!=i
            policy = Allocator.train(X[m],Y[m],penalty)
            decision = policy.decide(X[i],np.random.default_rng(381+i).permutation(4))
            values.append(float(((decision-.5)*Y[i]).mean()))
        validation[penalty] = np.mean(values)
    cheap = {name:np.mean([((ranking(heuristics(v)[name],np.random.default_rng(381+i).permutation(4))-.5)*Y[i]).mean()
                            for i,v in enumerate(X)]) for name in heuristics(X[0])}
    penalty = max(validation,key=validation.get)
    model = Allocator.train(X,Y,penalty)
    return dict(penalty=penalty,weights=model.coefficients,cv=validation,heuristics=cheap,
                fixed=max(cheap,key=cheap.get),cost_histories=len(X),curve=L.mean((0,1)).tolist())


if __name__=='__main__':
    print(json.dumps(choose(), indent=1, allow_nan=False))
