"""Diagnostic on the same changed, unpurchased inputs for each pair."""
import json
from pathlib import Path
from lab.freight_read import terms
from collections import Counter
def audit():
    total=Counter()
    for seed in range(89501,89533):
        h=json.loads(Path('roles_net',f'{seed}.json').read_text())
        masks=terms(h)
        masks['bypass']=masks['keep']+[sum(1<<h['order'].index(x) for x in [6,*range(h['j']+1,6)])]
        for k in ['chain','weave','bypass']:
            d=h['jobs'][k]
            def f(x,key):return any(x&m==m for m in masks[key])
            changed={x for x in range(256) if f(x,k)!=f(x,'keep')}
            full=d['rows']['full']
            total['cases']+=1
            for alt in ['proof','support','dormant','flat','blind']:
                other=d['rows'][alt]
                total[alt+' identical']+=int(other==full)
                untested=changed-set(dict(full[:16]))-set(dict(other[:16]))
                total[alt+' denominator']+=len(untested)
                def correct(rows,x):
                    return any(b and x&j==j for j,b in rows[:16])
                total[alt+' correct']+=sum(correct(other,x) for x in untested)
                total[alt+' full correct']+=sum(correct(full,x) for x in untested)
    return total
if __name__=='__main__':print(json.dumps(audit(),indent=2,sort_keys=True))
