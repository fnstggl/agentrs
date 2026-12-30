"""Audit the decision value on earlier prefixes, without opening any other answer."""
from audit import PROGRAMS,replay
from induced import Bank
from learning import Linear
from exact import prospective
from collections import Counter
import json,numpy as np

def diagnose(r,w):
    _,words,_=replay(r['index'])
    xs=[np.array([[(i//d)%8 for d in (1,8,64,512)] for i in seq]) for seq in words[:64]]
    b=Bank(xs,PROGRAMS)
    y0,_,_=replay(r['index'])
    summary=Counter()
    for i,(j,a,o,answer,k) in enumerate(r['path'],8):
        t=r['paid'][:i]
        y=y0[t]
        h=np.vstack([b.s,1-b.s,np.zeros((1,64),int),np.ones((1,64),int)])
        ok=np.unique(h[(h[:,t]==y).all(1)],axis=0)
        ask=ok.max(0)!=ok.min(0)
        if not ask.any() or ask[a]:continue
        p=prospective(b,t,y,w,force=True)
        assert p.offer==a and abs(p.expected-o[-1])<1e-9
        em=[v for v in p.options if ask[v[0]]]
        summary['bypassed']+=1
        summary['would_stop']+=int(p.expected<=0)
        summary['any_branch']+=int(any(z[2]!=z[3] for z in em))
        summary['negative_best_split']+=int(max(v[-1] for v in em)<0)
        summary['all_zero']+=int(all(v[-1]==0 for v in em))
    return summary

r=list(map(json.loads,open('records.jsonl')))
w=Linear(r[0]['writer'])
print(sum((diagnose(x,w) for x in r[2:] if x['policy']=='planned'),Counter()))
