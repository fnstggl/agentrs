"""Post-hoc crossing of the frozen diagnostic with paid blind observations.
Use no new queries. Keep symbolic grade separate from fresh VM results."""
from .regrade import load,truth,eval_tree
from .reopen import revisit
from .run import split
from collections import Counter
import json,sys
import numpy as np

def assess(r,q):
    y=truth(r['seed'])[0][r['kind']]
    seen=r['start']+r['buy']['live']['rows']
    # A counterexample is reported only after the behavior is locked.
    p=eval_tree(q['graph'])
    a,b=q['16']['head']
    pred=np.rint(p*a+b).astype(int)
    fits=all(pred[i]==v for i,v in seen)
    misses=np.where(pred!=y)[0]
    offers,tail,ask=split(r['seed'],r['start'])
    alternatives=np.array(offers).ravel()
    diff=alternatives[pred[alternatives]!=y[alternatives]]
    check=dict(fits=bool(fits),unseen_errors=len(misses),distinguishing_offers=len(diff),
               later_errors=int(sum(pred[tail]!=y[tail])))
    if len(diff):
        i=int(diff[0])
        check['witness']=[i,int(pred[i]),int(y[i])]
    return check

def main(raw,path):
    samples={(q['seed'],q['kind']):q for q in load(path)}
    for r in load(raw)[1:]:
        k=(r['seed'],r['kind'])
        if r['kind'] not in ('join','delay','nested'):continue
        q=samples[k]
        # The diagnostic selector is fixed. Replace only the records.
        alt=revisit(dict(r,buy=dict(live=r['buy']['blind'])))
        print(json.dumps(dict(seed=k[0],kind=k[1],live=assess(r,q),blind=alt)),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
