from lab.pressure_questions import planned
from lab.pressure_host import instrument,setup
from lab.pressure_proof import counter
from lab.pressure_live import batch
import sys
for seed in range(*map(int,sys.argv[1:])):
    for k in ('confirm','retry'):
        b,fn,G,j=instrument(seed,k)
        for opt in ({},{'mutate':False},{'script':True}):
            a,x,y,e,_=planned(seed,b,fn,setup(seed),**opt)
            f=batch(b,x,y,250000,5)[0]
            co=lambda m:counter(G[1:],j-1,k,m,list(range(5)),b)
            print(seed,k,opt,co(a),co(f),[r[8] for r in e],sum(r[2] for r in e),flush=True)
