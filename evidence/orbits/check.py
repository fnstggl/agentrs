"""Independent verification of frozen receipts. Run from evidence/orbits."""
import json, subprocess, sys
from collections import Counter
from itertools import product
from pathlib import Path
from datetime import date

r=json.loads(Path("receipts.json").read_text())
assert json.loads(subprocess.check_output(["node","fixture.js"]))==r
def row(y):
    return [[1,6,3,0,2,5,4][date(y,m,1).weekday()] for m in [11,5,3,12,2,7,1,9,10,6,4,8]]
prior=[row(y) for y in range(2011,2020)]
assert r["prior"]==prior
# No composition, no model. Learn all directly visible bijections.
maps=set()
for a,b in product(prior,repeat=2):
    p=dict(zip(a,b))
    if len(p)==len(set(p.values()))==7 and [p[x] for x in a]==b:
        maps.add(tuple(map(p.get,range(7))))
pool=set(tuple(p[x] for x in base) for base in prior for p in maps)
runs=r['records']
assert len(runs)==28 and sorted(t['year'] for t in runs)==list(range(2020,2048))
modes=list(r['graphs'])
tasks=list(product(range(28),range(12)))
resp=json.loads(subprocess.check_output([sys.executable,'-IB','../deliberation/fresh.py'],
    input=json.dumps([[json.dumps(r['graphs'][m]) for m in modes],tasks]),text=True))
counts=Counter()
for i,t in enumerate(runs):
    truth=row(t['year'])
    assert i==t["row"] and truth==t['truth']
    tr=t["trace"]
    left=pool.copy()
    seen=set()
    for (j,y),ev in zip(tr['paid'],tr['events'],strict=False):
        assert ev["action"]=="buy" and ev["j"]==j and y==truth[j] and j not in seen
        assert Counter(ev["forecast"])==Counter(p[j] for p in left)
        seen.add(j)
        left={p for p in left if p[j]==y}
    assert len(seen)==len(tr['paid'])==2 and tr['events'][-1]['action']=='stop'
    assert left=={tuple(tr['choice']['row'])}=={tuple(truth)}
    assert t["cold"]==truth==t["staticChoice"] and [j for j,y in t["fixed"]]==r['fixed']
    for j,y in enumerate(truth):
        if j in seen:continue
        counts["held"]+=1
        counts["direct_pairs"]+=int(next(iter(left))[j]==y)
        for mode,out in zip(modes,resp):
            counts[mode]+=int(out[12*i+j][-1]==y)
for k in ['held',*modes]:assert counts[k]==r["counter"][k]
print(json.dumps(dict(direct_maps=len(maps),profiles=len(pool),hits=counts)))
