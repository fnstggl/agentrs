"""Post-hoc ambiguity proof on all wrong live circuits. No new acquisitions."""
from lab.pressure_lag import setup,fixture,test,reference
from lab.pressure_check import independent
from lab.pressure_proof import event
from pathlib import Path
from collections import Counter
import json
from glob import glob
for f in sorted(glob('pressure2/main/*.json')):
    r=json.load(open(f))
    seed=r['seed']
    for kind,d in r['jobs'].items():
        w=d['grades']['live']['16'][2]
        if not w:continue
        b,fn,G,j=fixture(seed,kind)
        m=d['programs']['live']
        chosen=tuple(m[0][m[1]])
        true=G[j]
        X=setup(seed)+d['arms']['live'][0]
        a=X+test(seed+100000,16)
        print(seed,kind,'right wiring',sorted(map(tuple,m[0]))==sorted(G[1:]),'true',true,'live',chosen)
        print('observed differing commands per paid trace',[sum(event(true,v)!=event(chosen,v) for v in word) for word in X[8:]])
        print('training mismatches first 16, later 16',[sum(p!=q for word in words for p,q in zip(fn(word),independent(b,m,word))) for words in (X,a[16:])])
        print('witness',w,'host',fn(w),'live',independent(b,m,w))
        for location in range(1,len(G)):
            def swapped(word):
                s=(0,)*len(G)
                out=[]
                for v in word:
                    s,y=reference(G,location,kind,s,v)
                    out.append(y)
                return out
            print('same law on',G[location],'errors first 16, later 16',[sum(p!=q for word in words for p,q in zip(fn(word),swapped(word))) for words in (X,a[16:])])
        print('choices/competitors before/created/left',[ (e[0],e[1],e[2],e[8]) for e in d['arms']['live'][2]])
