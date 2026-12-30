"""Exhibit concrete equal-activation errors on the already frozen study."""
import json
from pathlib import Path
from lab.optics_read import truth

def alias(h):
    e=h['jobs']['rewired']
    perm=h['perm'].copy()
    perm[0],perm[4]=perm[4],perm[0]
    y=truth(perm)['stress']
    g=e['groups']
    def vector(x):return tuple((x&k).bit_count() for k in g)
    seen=dict(e['data']['live'])
    # A witnessed equality failure is stronger than a wrong coefficient.
    twins=[]
    for x in seen:
        for a in range(9):
            if not x>>a&1:continue
            for b in range(9):
                if x>>b&1:continue
                other=x^(1<<a)^(1<<b)
                if vector(x)==vector(other) and y[x]!=y[other]:
                    twins.append([x,y[x],other,y[other],vector(x),other in seen])
    base=h['jobs']
    same=[q for q in base if q!='rewired' and base[q]['data']['live']==e['data']['live']]
    return dict(seed=h['seed'],status=e['status'],matches=same,distinct=len(set(x[2] for x in twins)),
                witness=twins[:1])
if __name__=='__main__':
    for i in range(70810,70826):print(json.dumps(alias(json.loads(Path('rays',f'{i}.json').read_text()))))
