"""Post hoc trace only. No new labels, no changes to any locked scores.
Resolve semantic uncertainty before admitting an operation to persistent memory.
"""

from .fold import initial,refine,prune,classes
from .fold import eval1
from .contour import consolidate
from .contour_check import rows
from .contour_host import history
from .graph import check
import json
from pathlib import Path
import numpy as np

from .contour_memory import admit

def replay(X,Y,T):
    bill=[0,0]
    B=initial(X[:8],Y[:8],T,bill)
    prefix=len(B)
    early=admit(B,T,[],[])[0]
    for j in range(8,16):
        B=refine(B,classes(X[:j]),classes(X[:j+1]))
        B=prune(B,X[j:j+1],Y[j:j+1],T,bill)
    table,alive=admit(B,T,X[16:],Y[16:])
    return table,prefix,B,alive,bill,early

def freeze(t):
    return t if type(t)==int else (t[0],freeze(t[1]),freeze(t[2]))

def check_history(r):
    s=r['seed']
    cal,job=history(s)
    # Only the original 363 calibration answers and logged practice labels.
    A=np.array([[[cal(k,i,j) for j in range(11)] for i in range(11)] for k in range(3)])
    first=r['practice'][0]
    h=consolidate(freeze(first['tree']),A)
    A=np.concatenate((A,h[None]))
    data=job(1,'second')[0]
    print('history',s)
    for q in r['practice'][1:]:
        X=rows(data,[v[0] for v in q['events']])
        T=A[q['ids']]
        seen=q['Y']
        table,prefix,B,alive,bill,early=replay(X,seen,T)
        print('slots',q['ids'],'prefix',prefix,'at16',len(B),'at32',len(alive),'body evaluations',bill[0])
        if table is not None:
            # Only now check against the dual of a selector (the other input).
            w,z=np.indices((11,11))
            dual=np.where(h==w,z,w)
            check(np.array_equal(dual,table))
            print('consensus at 8 and 16',np.array_equal(early,dual),np.array_equal(admit(B,T,[],[])[0],dual))
            chosen=freeze(q['tree'])
            valid=[t for t,rev in alive if not rev]
            print('chosen',chosen,'survivors',valid[:3],'distinct',len(set(valid)))
            print('earliest rejection',next((j+1 for j,(x,y) in enumerate(zip(X,seen)) if eval1(chosen,x,T)!=y),None))
            print('table matches dual on 121 pairs')
            return
    print('reject')

if __name__=='__main__':
    for path in sorted(Path('contours/main').glob('*.json')):
        r=json.loads(path.read_text())
        if r['failed']:check_history(r)
