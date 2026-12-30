"""Counterfactual diagnostic only. Enumerate previously untried single-edge changes.
Ground truth only grades the edits. It is not supplied to the search process.
"""
import json
from pathlib import Path
from lab.pressure_host import setup,test,instrument
from lab.pressure_proof import event,counter
from lab.chamber import say
import numpy as np
for f in sorted(Path('pressure/main').glob('*.json')):
    r=json.loads(f.read_text())
    seed=r['seed']
    for k in ('confirm','retry'):
        d=r['jobs'][k]
        x=setup(seed)+d['commands']+test(seed+100000,16)
        b,fn,G,j=instrument(seed,k)
        for name,n in [('live',16),('restart16',16),('restart32',32)]:
            w=d['proofs'][name]
            if w is None:continue
            A,i,(g,y)=d['programs'][name]
            if i<0:
                print(seed,k,name,'no growth')
                continue
            model=(tuple(map(tuple,A)),i,(g,y))
            edges=set()
            for row in x[:n]:
                s=0
                for v in row:
                    e=event(A[i],v)
                    edges.add((s,e))
                    s=g[s][e]
            alt=[]
            full=[]
            base=say(model,x[:n])
            for s in range(len(g)):
                for e in range(3):
                    if (s,e) in edges:continue
                    old=g[s][e]
                    for t in range(len(g)):
                        if t==old:continue
                        g[s][e]=t
                        assert np.array_equal(base,say(model,x[:n]))
                        alt.append((s,e,t))
                        if counter(G[1:],j-1,k,model,d['models'][name][str(n)][1],b) is None:full.append(alt[-1])
                    g[s][e]=old
            print(seed,k,name,'unseen',3*len(g)-len(edges),'alternatives',len(alt),'exact',full)
