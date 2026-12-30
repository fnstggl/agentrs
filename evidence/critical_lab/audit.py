"""Separate reconstruction of measurements and explanatory alternatives."""
import numpy as np, json, sys, gzip, base64
from pathlib import Path
from itertools import combinations
from project import inputs,project

def subsets(g):
    # Bron-Kerbosch maximal sets independently from edge incidence
    near=[set() for _ in range(10)]
    for j,(a,b) in enumerate(combinations(range(10),2)):
        if g&(1<<j):
            near[a].add(b)
            near[b].add(a)
    def visit(r,p,x):
        if not (p or x):yield sum(1<<i for i in r)
        while p:
            a=p.pop()
            yield from visit(r|{a},p&near[a],x&near[a])
            x.add(a)
    return sorted(visit(set(),set(range(10)),set()))

def read(ts,x):
    return max(sum(y for j,y in enumerate(x) if (m>>j)&1) for m in ts)

def inspect(r):
    i,k=r['seed'],r['kind']
    start,late,q=inputs(i)
    a=project(i,k)
    head=a(start[0])
    assert r['first']==[[x,a(x)] for x in start]
    assert r['extra']==[[x,a(x)] for x in late]
    xs=list(start)
    for e in r['live_trace']:
        x=e['x']
        assert x==e['options'][e['index']]
        assert e['result']==a(x)
        assert e['forecast']==[read(subsets(g),x) for g in e['graphs']]
        assert e['terms']==subsets(e['graphs'][0])
        xs.append(x)
    t=xs+late
    truth=[a(x)-head for x in t+q]
    for c in r['control'].values():
        for x,y,_ in c['actions']:assert a(x)==y
    bank={n:v['terms'] for n,v in (r['control']|r['arms']).items()}
    live=bank['learn']
    assert all(read(live,x)==y for x,y in zip(xs,truth))
    bank.update(restore=live,sham=live,path_cut=live[1:] or live)
    for name,h in bank.items():
        hits=[read(h,x)==y for x,y in zip(t+q,truth)]
        assert r['grades'][name]==[sum(hits[32:])]*2+[sum(hits[:16]),sum(hits[:32])]
    graph=r['posthoc']['pair_graph']
    assert [read(subsets(graph),x) for x in t+q]==truth
    assert max(sum(read(subsets(g),x)==y for x,y in zip(q,truth[32:])) for g in r['posthoc']['bank'])==r['posthoc']['winner_limit']
    # An alternative in the actual D01 language without a target label:
    # add any allowed path not contained in the deployed graph, or remove
    # an unnecessary one. A distinguishing duration mask is its own proof.
    # Completeness follows by taking the downward closure of all terms.
    for m in range(1,1024):
        if any((m&p)==m for p in live):continue
        if all(read([m],w)<=z for w,z in zip(xs,truth)):
            rival=[p for p in live if (p&m)!=p]+[m]
            break
    else:
        for m in live:
            rival=[p for p in live if p!=m]+[1<<i for i in range(10)]
            if all(read(rival,w)==z for w,z in zip(xs,truth)) and m.bit_count()>1:break
        else:return None
    x=[(m>>j)&1 for j in range(10)]
    assert read(live,x)!=read(rival,x) and all(read(rival,w)==z for w,z in zip(xs,truth))
    return dict(seed=i,kind=k,alternate=rival,x=x,predictions=[read(h,x) for h in (live,rival)])

def main():
    pre=json.loads(gzip.decompress(base64.b64decode(''.join(f.read_text() for f in sorted(Path().glob('learn??.txt'))))))
    X=np.array([e[3] for e in pre])
    y=np.array([e[4]-e[5] for e in pre])/48
    assert np.allclose(np.linalg.solve(X.T@X+.5*np.eye(X.shape[1]),X.T@y),json.loads(Path('prior.json').read_text())['v'])
    rows=[json.loads(z) for z in Path(sys.argv[1]).read_text().splitlines()]
    assert [(r['seed'],r['kind']) for r in rows]==[(i,k) for i in range(8051,8059) for k in ('relay','fork','serial','offset')]
    witnesses=[inspect(r) for r in rows]
    print('rechecked',len(rows),len(rows)*len(rows[0]['grades']),'alternative witnesses',sum(w is not None for w in witnesses))
    print(json.dumps(witnesses,separators=(',',':')))
    for ks in (['relay'],['fork'],['relay','fork'],['serial','offset']):
        group=[r for r in rows if r['kind'] in ks]
        print(ks,'out of',len(group)*192)
        print({name:sum(r['grades'][name][0] for r in group) for name in group[0]['grades']})
        print('covered selected best',*[sum(r['posthoc'][k] for r in group) for k in ['exact','selected','winner_limit']])
        print('paid by buyer', {name:sum(t[2] for r in group for t in r['control'][name]['actions']) for name in group[0]['control']})
        for name in ['learn','cold16','cold32','extended32']:
            a=[(r['control']|r['arms'])[name] for r in group]
            print(name,round(sum(v['cpu'] for v in a),4),np.sum([v['book'] for v in a],axis=0))
    print('wall',sum(r['wall'] for r in rows),'artifacts',sum(r['programs'] for r in rows))
if __name__=='__main__':main()
