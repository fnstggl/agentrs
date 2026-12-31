"""Estimate future intervention errors. Keep the original paired purchase timing separate."""
from pathlib import Path
import json,resource,sys
import numpy as np
from lab.graph import check
from rollup.practice import now,since
from work.route import digest,canonical,commit_once
from .mass import draw,predict_small,fingerprint


def simulate(example):
    i = example['i']
    prefix = example['observed']
    codes = example['codes']
    check(example['commit']==digest(canonical([codes,prefix])))
    y = prefix[i%2]
    flip = 1-y[0]
    check(y[0]==y[1])
    paid = [(code,r^flip) for code,r in zip(codes[:14],y[2:],strict=True)]
    samples,features,bill = draw(2,paid,64,18996350+i)
    predictions = predict_small(samples,codes[14:])
    record = dict(i=i,draw=fingerprint(samples),cost=bill,features=fingerprint(features),
                  predictions=digest(predictions.tobytes()),tests=predictions.size)
    record['before'] = digest(canonical(record))
    reply = np.array(example['future'][i%2])^flip
    loss = (predictions!=reply).sum(1)
    record['errors'] = loss.tolist()
    return record,features,loss


def source():
    files = ('receiver/mass.cpp','receiver/mass.py','receiver/disagree.py','receiver/marginal.md',
             'receiver/review/solver.cpp','receiver/review/solver.py','receiver/lessons.py')
    return {p:digest(Path(p).read_bytes()) for p in files}


def produce(root):
    base = root/'outlook'
    base.mkdir(parents=True,exist_ok=True)
    paid = root/'practice'
    index = json.loads((paid/'index').read_bytes())
    check(len(index)==500)
    commit_once(base/'key',canonical(dict(paid=digest(canonical(index)),sources=source())))
    results = []
    for j,expected in enumerate(index):
        t = now()
        dest = base/f'{j}.json'
        cache = base/f'{j}.raw'
        if not dest.exists() or not cache.exists():
            block = json.loads((paid/f'{j}.json').read_bytes())[0]
            check(digest(canonical(block))==expected)
            rows,x,y = zip(*(simulate(a) for a in block))
            raw = np.concatenate((np.stack(x),np.stack(y)[:,:,None]),axis=2).astype('<i4').tobytes()
            data = dict(rows=rows,arrays=digest(raw))
            commit_once(cache,raw)
            if not dest.exists():
                commit_once(dest,canonical([data,dict(time=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)]))
            check(canonical(data)==canonical(json.loads(dest.read_bytes())[0]))
        rec = json.loads(dest.read_bytes())[0]
        check(digest(cache.read_bytes())==rec['arrays'])
        results.append(digest(canonical(rec)))
    commit_once(base/'index',canonical(results))
    print(digest(canonical(results)),len(results))


if __name__=='__main__':
    produce(Path(sys.argv[1]))
