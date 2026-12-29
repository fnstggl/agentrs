"""Selection-only replay. Use one earlier support to choose a convention.
Read losses only after all policy decisions. Run after convention_study.py.
"""
import json
import argparse
from pathlib import Path
import numpy as np
from summarize import paired


def mode(ids):
    return int(np.bincount(ids,minlength=4).argmax())


def orientation(s):
    return int(s[0]<0)+2*int(s[1]<0)


def plan(blocks):
    # The only information transferred across problems is the choice made
    # on support. Ground truth and query labels cannot influence this function.
    rows=[]
    for i,block in enumerate(blocks):
        def first(source,label):
            return next(r for r in source if r['case']==label)
        other=blocks[(i+1)%len(blocks)]
        seed=first(block,'compose')
        take=lambda b:orientation(first(b,'compose')['signs'])
        choices=dict(base=0,one_8=seed['initial_sign'],one_32=take(block),
                     pure=orientation(first(block,'switch')['signs']),
                     foreign=take(other),
                     consensus=mode([take(b) for b in blocks if b is not block]))
        rows.append(choices)
    return rows


def read(data,canonical=None):
    selections=plan([[{k:r[k] for k in ('initial_sign','signs','case')} for r in u['rows']]
                     for u in data])
    assert len({u['seed'] for u in data})==len(data)
    if canonical is not None:
        for i,b in enumerate(data):
            choices=canonical[str(b['seed'])]
            selections[i]['canonical']=choices['index']
    out={'selection':selections}
    for case in ('compose','old','switch'):
        all_scores=[]
        for i,b in enumerate(data):
            by=[r for r in b['rows'] if r['case']==case]
            assert len(by)==4
            rows=by[1:]
            def v(key):
                return np.mean([key(r) for r in rows],axis=0)
            scores={n:v(lambda r:r['fixed_by_sign'][c]) for n,c in selections[i].items()}
            scores['joint']=v(lambda r:r['fixed'])
            all_scores.append(scores)
        table={k:np.stack([a[k] for a in all_scores]) for k in all_scores[0]}
        ref=table['one_32']
        out[case]={k:dict(mse=v.mean(0).round(6).tolist(),penalty8=paired((v-ref)[:,0]),
                          penalty32=paired((v-ref)[:,-1])) for k,v in table.items()}
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('files',nargs='+')
    p.add_argument('--canonical')
    a=p.parse_args()
    data=[json.loads(line) for file in a.files for line in Path(file).read_text().splitlines()]
    assert [b['idx'] for b in data]==list(range(12))
    canonical=json.loads(Path(a.canonical).read_text()) if a.canonical else None
    print(json.dumps(read(data,canonical),indent=2,allow_nan=False))
