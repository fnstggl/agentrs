"""Post-hoc decomposition on existing logs. No replacement scores."""
import warnings,json
import numpy as np
from .report import rows
from .audit import symbolic,grid,learn,unpack
from lab.junction_episode import inputs
from lab.junction import forecasts,library
from lab.junction_vm import emit
from lab.graph import Program
from collections import Counter

G=grid()
laws,_=learn()
with open('junction/audit.jsonl') as f:audit=list(map(json.loads,f))
assert len(audit)==64
print('replayed',sum(r['pre'] for r in audit),'new purchases',sum(r['vm'] for r in audit),'program scores')
print('asked',sum(r['checked'] for r in audit if r['kind'] not in ('keep','reverse')),'settings per structural arm per horizon')
print('continuous',sum(r['continuous']==1 for r in audit),'of',len(audit),'max rel',max(r['worst'] for r in audit))
warn=Counter()
count=0
for r in rows():
    if r['kind'] in ('keep','reverse'):continue
    model,plan=r['model'],r['plan']
    if r['kind']=='line':
        Z=inputs(model,G,'inverse')
        assert (Z[:,:3]==0).sum()==len(Z)
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter('always')
            P,_=forecasts(laws,library(5),Z)
            warn.update(str(w.message) for w in ws)
        assert np.isfinite(P).all()
        # Independent zero-safe arithmetic over every tree and setting.
        def run(t):
            if isinstance(t,int):return Z[:,t]
            a,b=run(t[1]),run(t[2])
            return a+b if t[0]==0 else a*b/(a+b)
        for p,t in zip(P,library(5)):
            np.testing.assert_allclose(run(t),p,rtol=1e-12,atol=1e-12)
        count+=P.size
    if r['16']['live']['within']==1:continue
    prog=emit(model,unpack(plan),laws,G)[0]
    values=np.array(Program.load(prog).run(list(range(len(G)))))/1e7
    symbolic_values=symbolic(model,plan,G)
    seen=r['loads']
    X=np.array([values[i] for i,y in seen])
    print(r['h'],r['kind'],'max relative error before affine head',max(abs(values/symbolic_values-1)),
          'fit range',X.min(),X.max(),'all',values.min(),values.max(),'head',r['16']['live']['head'])
print('inverse line forecasts rechecked',count,'warnings',warn)
