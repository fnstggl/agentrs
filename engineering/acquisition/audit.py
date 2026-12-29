"""Arithmetic on the two public R48 records. No import of worker code."""
import sys
from pathlib import Path
from collections import Counter
import json
import numpy as np

def paths(spec):
    """Follow only dependencies of the output through the specified rounds.
    Input x, initial s and zero initial v have no ancestors.
    """
    spec=json.loads(spec)
    hits=set()
    def walk(ref,t):
        if ref in ('s','v'):
            if t: walk(spec[ref],t-1)
        elif ref.startswith('n') and (ref,t) not in hits:
            hits.add((ref,t))
            for p in spec['nodes'][int(ref[1:])][1:]:
                if isinstance(p,str): walk(p,t)
    walk(spec['out'],spec['rounds']-1)
    return {spec['nodes'][int(n[1:])][0] for n,t in hits}

def show(d):
    return f'n {len(d)} wins {sum(d>0)} ties {sum(d==0)} mean {d.mean():.6f} total {d.sum():.4f}'

def main(gpu,cpu):
    wanted=['v3_arena_cnf0','v3_usual_cnu0','v3_memory_mem0']
    records={obj['name']:obj for obj in map(json.loads,Path(gpu).read_text().splitlines()) if obj['name'] in wanted}
    a,b,m=[records[k] for k in wanted]
    assert all(r['complete'] for r in (a,b,m))
    for part in ['new','known']:
        s,u=a['results'][part],b['results'][part]
        assert s['families']==u['families'] and len(s['families'])==96
        f=np.asarray(s['families'])
        key=next(k for k in s['by_problem'] if '.found:' in k)
        ours=np.array(s['by_problem'][key])
        base=np.array(u['by_problem']['copies'])
        old=np.array(next(v for k,v in s['by_problem'].items() if '.old:' in k))
        d=base-ours
        print(part, 'found, copies, old',ours.mean(),base.mean(),old.mean())
        print('cost ratio',s['loss'][key]['all in']/u['loss']['copies work'])
        for name,v in [('copies',d),('old',old-ours)]:
            half=2.364624*v.reshape(8,-1).mean(1).std(ddof=1)/np.sqrt(8)
            print(name,show(v),'CI',np.round([v.mean()-half,v.mean()+half],6))
        for kind in sorted(set(f)):
            print(kind,show(d[f==kind]),'means',np.round([ours[f==kind].mean(),base[f==kind].mean()],5))
        if part=='new': print('without order',show(d[f!='order']))
    z=m['sets']['found']
    print('starter graphs',len(z),'history cost',m['paid'])
    print('raw',Counter(op for g in z for op in {n[0] for n in json.loads(g)['nodes']}))
    print('ancestors',Counter(op for g in z for op in paths(g)))
    r=json.loads(Path(cpu).read_text())
    scores=r['loss with price']
    for name,control in [(r['locked']['diagnostic'],r['locked']['cheap']),('diagnostic 4','local gate 4'),
                         ('diagnostic as the first lot says','local gate as the first lot says')]:
        delta=np.array(scores[control])-scores[name]
        print(control,delta, 'relative',delta[0]/scores[control][0], 'reversal fraction',delta[2]/delta[1:].sum())

if __name__=='__main__': main(*sys.argv[1:])
