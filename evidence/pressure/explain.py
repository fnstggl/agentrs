"""Post-hoc diagnostic. Did the experiment rule out a wrong transition?"""
from lab.pressure_host import instrument,setup,test
from lab.pressure_proof import counter
from lab.pressure_live import learner,grade,responses,localize
from lab.chamber import senses,frontier,say
from pathlib import Path
import json,numpy as np,sys
for f in sorted(Path(sys.argv[1]).glob("*.json")):
    r=json.loads(f.read_text())
    for k in ('confirm','retry'):
        d=r['jobs'][k]
        if d['proofs']['live'] is None and d['proofs']['restart16'] is None:continue
        seed=r['seed']
        b,fn,G,j=instrument(seed,k)
        target=tuple(sorted(G[1:]))
        x=setup(seed)+d['commands']+test(seed+100000,16)
        y=list(map(fn,x))
        pool,_,flip=learner(b,x[:8],y[:8],[0]*3)
        z=grade(y,b,x,flip)
        i=target.index(G[j])
        t=z-responses([target[:i]+target[i+1:]],x)[0]
        m=d['programs']['live']
        print(seed,k,'initial',len(pool),'present',target in pool,'wiring found',m[0]==list(map(list,target)),'true locus',m[1]==i,'train errors',int((say(m,x[:16])!=z[:16]).sum()),'next errors',int((say(m,x[16:])!=z[16:]).sum()))
        for n in (16,32):
            edits,attempts=frontier(senses(G[j],np.array(x[:n])),t[:n],cap=500000,up_to=65)
            valid=sum(counter(G[1:],j-1,k,(target,i,v),list(range(5)),b) is None for v in edits)
            print('   given correct location at',n,'states',len(edits[0][0]) if edits else None,'attempts',attempts,'consistent',len(edits),'exact',valid,'live search',sum(e[7][2] for e in d['events']),'cold',d['cost'][str(n)][0][5],flush=True)
