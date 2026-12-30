"""Use the measurements from the frozen run, no corrective purchases."""
from .regrade import load,truth,eval_tree,X
from lab.reopen_merge import solve
from lab.merge_writer import emit
from .run import cpu,sha,split
import json,sys
import numpy as np

def revisit(r):
    rows=r['start']+r['buy']['live']['rows']
    s=cpu()
    t,w,via=solve(rows)
    program=emit(t)
    sec=cpu()-s
    y=truth(r['seed'])[0][r['kind']]
    ask=split(r['seed'],r['start'])[2]
    out=dict(seed=r['seed'],kind=r['kind'],via=via,graph=t,vm=sha(program),cpu=sec,work=w)
    v=eval_tree(t)
    for n,data in [('16',rows),('32',rows+r['later'])]:
        ids,z=np.asarray(data).T
        a=min([1,-1],key=lambda a:np.var(z-a*v[ids]))
        b=float((z-a*v[ids]).mean())
        pred=np.rint(a*v+b)
        out[n]=dict(correct=int(sum(pred[ask]==y[ask])),all=int(sum(pred==y)),head=[a,b])
    return out
if __name__=='__main__':
    for path in sys.argv[1:]:
        for r in load(path)[1:]:
            if r['kind'] in ('join','delay','nested','keep','reverse'):
                print(json.dumps(revisit(r)),flush=True)
