"""A fixed-address program needs only one gather. Measure the alternative."""
import json
from lab.graph import Program
from lab.freight import fresh,compile_body
from lab.optics_trial import run
from pathlib import Path
from lab.freight_read import terms
import numpy as np
raw=compile_body(np.arange(256))
sizes=[]
for i in range(87110,87142):
    h=json.loads(Path('freight',f'{i}.json').read_text())
    ps=terms(h)
    programs=[]
    checks=[]
    for k in ['bridge','return','weave','chain']:
        d=h['jobs'][k]
        y=[any(x&m==m for m in ps[k]) for x in range(256)]
        for n in [16,32]:
            p=Program(dict(initial=[],nodes=[['input'],['gather',0,fresh(raw,d['rows']['active'][:n])]],out=1))
            programs.append(p.dump())
            checks.append((d['scores']['active'+str(n)][1],y))
            sizes.append(len(p.dump()))
    for z,(errors,y) in zip(run(programs,[[x] for x in range(256)]),checks):
        assert sum(a!=b for a,b in zip(z,y))==errors
print(len(sizes),min(sizes),max(sizes))
