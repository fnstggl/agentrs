"""Post-hoc oracle only. Never imported by the learner. Audit stored data without purchases."""
from collections import deque, Counter
from itertools import permutations
from pathlib import Path
import json,sys
from .context_report import basic,read
from .context_graph import basis
from .segmented import solve
from .stream_synth import fit,walk
from .stream_probe import key
from test_stream_edit import trace

def shortest(m,t):
    queue=deque([(0,0,())])
    seen=set()
    while queue:
        i,j,w=queue.popleft()
        if m['labels'][i]!=t['labels'][j]:
            return w
        if (i,j) in seen:
            continue
        seen.add((i,j))
        for a,(x,y) in enumerate(zip(m['graph'][i],t['graph'][j],strict=True)):
            queue.append((x,y,w+(a,)))
    return None

def oracle(b,reset,buttons,order):
    # Independent finite family supplied only to the verifier.
    g=[list(x) for x in b['graph']]
    y=list(b['labels'])
    for i in range(3):
        g[i][reset]=len(g)
        armed=[i]*4
        g.append(armed)
        y.append(y[i])
        for a,k in zip(buttons,order,strict=True):
            armed[a]=len(g)
            wait=[i]*4
            wait[k]=g[i][a]
            g.append(wait)
            y.append(y[i])
    return dict(graph=g,labels=y)

def check(r):
    b,t,d=basic(r,r['seed'],'terminal')
    spec=basis(d[:8],True)
    reset,=spec[2]
    buttons=sorted(spec[1])
    exact=[]
    for order in permutations(buttons):
        x=oracle(b,reset,buttons,order)
        if all(trace(x,w)==y for w,y in d[:16]):
            exact.append((order,x))
    assert sum(shortest(x,t) is None for _,x in exact)==1
    g=r['graphs']['live']
    m=dict(graph=g,labels=fit(g,d[:16]))
    assert all(trace(m,w)==y for w,y in d[:16])
    w=shortest(m,t)
    panel=solve(spec,d[:16],Counter())
    raw,labels=panel[0].compile()
    model=dict(graph=raw,labels=labels)
    z=shortest(model,t)
    row=dict(seed=r['seed'],exact=w is None,pre_refit_exact=z is None,
             refit_changed=shortest(m,model) is not None,reset=reset,
             structures=len(panel),oracle_orders=[p for p,x in exact],
             chosen=panel[0].label(),truth_structure_in_pool=any(
                p.h==2 and p.end==reset and p.group=='detail' for p in panel))
    assert row['truth_structure_in_pool']
    if w is not None:
        row.update(witness=w,expected=trace(t,w),deployed=trace(m,w))
    if z is not None:
        p=panel[0]
        c=()
        for a in z[:-1]:
            c=p.next(c,a)
        k=p.address(c,z[-1])
        i=p.lamps.index(trace(t,z)[-2])
        row['unbound'] = i not in p.obs.get(k,{})
        row['same_prior_alternatives']=sum(
            f[i]!=p.support(k)[0][0][i] and mass==p.support(k)[0][1] for f,mass in p.support(k))
    return row

def report(root):
    records=[check(r) for h in range(8) for r in read(root/f'seg{h}.jsonl',16)[::2]]
    return dict(terms=Counter((len(r['oracle_orders'])==1,r['exact']).__repr__() for r in records),
                scopes=Counter(str((r['chosen'][1]==r['reset'],r['chosen'][2])) for r in records),
                counts={k:sum(bool(r.get(k)) for r in records) for k in
                        ('pre_refit_exact','refit_changed','unbound','same_prior_alternatives','truth_structure_in_pool')},
                lengths=Counter(len(r['witness']) for r in records if not r['exact']),records=records)

if __name__=='__main__':
    assert __debug__
    print(json.dumps(report(Path(sys.argv[1])),indent=1))
