"""Audit 32-label headroom of the already-generated passive archive only."""
import json
from diagnose import active
from screen import reconstruct
from tables import load
from grammar import head,apply,export
import numpy as np

def bound(slot,t):
    return int(np.bincount(slot*3+t,minlength=9).reshape(3,3).max(1).sum())

def audit(z,model,motifs,buyers):
    x,y,q,t=load(z['name'],z['seed'])
    s,meta,_=active(x,y,z['seed'],model,motifs,buyers,'fixed')
    assert s.record==z['archive']
    assert len(s.birth)==len(z['hindsight'])
    result=[]
    for c,stored in zip(s.birth,z['hindsight'],strict=True):
        g=export(c,s.memory[c],np.arange(16),y[:16],s.d)
        test=apply(g,q)
        outcomes=[int((head(apply(g,x),np.arange(n),y[:n])[test]==t).sum()) for n in (16,32)]
        assert stored[4]==outcomes[0]
        result.append([*outcomes,bound(test,t)])
    assert len(result)==z['bank']
    return dict(name=z['name'],seed=z['seed'],scores=result,upper=list(map(max,zip(*result))))
if __name__=='__main__':
    model,motifs,buyers,_=reconstruct()
    for z in map(json.loads,open('diagnostic.jsonl')):
        if z.get('mode')=='fixed':
            print(json.dumps(audit(z,model,motifs,buyers),separators=(',',':')),flush=True)
