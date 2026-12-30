"""Explain archived mistakes offline. Never send the truth or posterior to search."""
import json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from .tread import Words
from .tread_bound import terrains,residue,endpoint,device
from .graph import check


def wide():
    # Full library with equal wiring prior, balanced aperiodic floor.
    w=Words(4)
    keys,_=w.closure(tuple(np.flatnonzero((w.coords[:,:2]==0).all(axis=1))))
    maps=w.tables(keys)
    # Remap arbitrary state IDs to the 2-D coordinates used by the
    # balanced aperiodic terrain masks. Choose independent commands.
    columns=[]
    for m in maps:
        projections=[0,1,2,3]
        for i in projections:
            for j in range(i):
                plane=m[(w.coords[:,[a for a in projections if a not in (i,j)]]==0).all(1)]
                if len(set(plane))==16:
                    renumber=np.argsort(plane)
                    columns.append(renumber[m])
                    break
            else:
                continue
            break
    check(len(columns)==560)
    return np.array(columns)


def infer(maps,payload,k,support):
    whole,masks=terrains()
    positions=payload['rows'][:k]
    yes=np.zeros(256,dtype=np.int64)
    z=0
    weights={}
    obs=[(residue(w),y) for w,y in positions]
    for i,m in enumerate(maps):
        bits=whole
        for a,y in obs:
            bits &= masks[m[a]] if y else ~masks[m[a]]
            if not bits:
                break
        if bits:
            weights[i]=bits.bit_count()
            z+=weights[i]
            yes+=np.array([(bits&mask).bit_count() for mask in masks])[m]
    check(set(weights).issubset(set(support)) and z>0)
    target=device(payload['history'],payload['job'],payload['kind'])
    out=endpoint(target['graph'][0])
    ids=np.flatnonzero(((maps==0)==(out==0)).all(1))
    check(len(ids)==1 and ids[0] in weights)
    correct=np.array(target['labels'])[out]
    return dict(wide_actual=float(((yes*2>z)==correct).mean()),
                wide_possible=len(weights),wide_true_prob=weights[ids[0]]/z,
                wide_predicted=float(np.maximum(yes,z-yes).mean()/z),
                true_in_support=int(ids[0] in support),learner_possible=len(support))


def read(folder):
    for path in sorted(Path(folder).glob('h*.jsonl')):
        lines=path.read_text().splitlines()[1:]
        scores=path.with_suffix('.grade').read_text().splitlines()
        for i,(line,grade) in enumerate(zip(lines,scores,strict=True)):
            job=json.loads(line)
            p=job['payload']
            if p['kind'] in ('two','three'):
                for k in (16,32):
                    yield (p['history'],p['job'],p['kind'],i%2,k),p,job['meta'][str(k)]['remaining'],json.loads(grade)['scores']


def explain(paths,bounds):
    maps=wide()
    groups=defaultdict(list)
    for path in paths:
        for key,p,remaining,s in read(path):
            h,j,kind,arm,k=key
            extra=infer(maps,p,k,remaining)
            a=bounds[key]
            r=dict(**extra,conditional_expected=a['ceiling'],privileged_actual=a['realized'],
                   privileged_single=int(a['possible']==1),privileged_possible=a['possible'],
                   floor=s['learned'][str(k)]['floor']/256,live=s['learned'][str(k)]['hits']/256,
                   batch=s['batch'+str(k)][str(k)]['hits']/256)
            groups[f'{h//100}_{kind}_{arm}_{k}'].append(r)
    check(len(groups)==16 and all(len(g)==32 for g in groups.values()))
    return {tag:{f:sum(a[f] for a in rows)/len(rows) for f in rows[0]}
            for tag,rows in groups.items()}


if __name__=='__main__':
    bounds={(r['h'],r['j'],r['kind'],r['arm'],r['cap']):r
            for r in json.loads(Path(sys.argv[1]).read_text())}
    print(json.dumps(explain(sys.argv[2:],bounds),sort_keys=True,indent=2))
