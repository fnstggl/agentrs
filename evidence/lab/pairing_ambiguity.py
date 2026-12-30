"""Post-hoc identifiability check. No policy fitting. Assume no label noise."""
from pathlib import Path
import json,sys
import numpy as np
from .pairing_switch import spaces
from .worlds.pairing import problem

def audit(panel,q,truth,arm,n):
    x=arm['x'][:n]
    y=np.array(arm['y'][:n])
    state=panel.start()
    for j,v in zip(x,y):
        panel.update(state,j,v)
    consistent=~((state[0]>0)&(state[1]>0)).any(1)
    cells=panel.cells[consistent][:,q]
    count=int(consistent.sum())
    assert count>0
    seen=(state.sum(0)[consistent][np.arange(count)[:,None],cells]>0)
    pred=state[1][consistent][np.arange(count)[:,None],cells]>0
    forced=seen.all(0)&(pred==pred[:1]).all(0)
    assert (pred[0,forced]==truth[q][forced]).all()
    conflict=(seen&pred).any(0)&(seen&~pred).any(0)
    # For every forced label all consistent partitions have a labelled witness.
    # Non-forced includes any consistent partition where its cell is still unseen.
    def wrong(k):
        c=panel.cells[arm['selections'][k]]
        net=np.bincount(c[x],weights=2*y-1,minlength=16)
        return (net[c[q]]>=0)!=truth[q]
    frozen=panel.cells[arm['selections']['mix16'],q]
    # An oracle may assign the optimal label to each cell of this fixed graph.
    zeros=np.bincount(frozen[forced&(truth[q]==0)],minlength=16)
    ones=np.bincount(frozen[forced&(truth[q]==1)],minlength=16)
    unavoidable=int(np.minimum(zeros,ones).sum())
    live=wrong('mix16')
    cold=wrong('mix'+str(n)) if n>=16 else None
    return (count,int(forced.sum()),int(conflict.sum()),
            int((live&forced).sum()) if n>=16 else 0,int((cold&forced).sum()) if n>=16 else 0,unavoidable)

def read(files):
    raw={}
    for f in files:
        for line in Path(f).read_text().splitlines():
            e=json.loads(line)
            (a,b,sale,q,other),truth,(kind,u,v)=problem(e['seed'],e['i'])
            space=spaces(a,b)['mix']
            for m in ('old','balanced','flat'):
                for n in (8,16,32):
                    k=f'{kind}/{m}/{n}'
                    raw.setdefault(k,[]).append(audit(space,q,truth,e['arms'][m],n))
    return {k:dict(jobs=len(r),median_consistent=float(np.median(np.array(r)[:,0])),
                   forced=int(np.sum(np.array(r)[:,1])),conflict=int(np.sum(np.array(r)[:,2])),
                   unique_all=int(np.sum(np.array(r)[:,1]==16)),
                   frozen_wrong_on_forced=int(np.sum(np.array(r)[:,3])) if not k.endswith('/8') else None,
                   forced_collision_floor=int(np.sum(np.array(r)[:,5])) if not k.endswith('/8') else None,
                   cold_wrong_on_forced=int(np.sum(np.array(r)[:,4])) if not k.endswith('/8') else None) for k,r in raw.items()}
if __name__=='__main__':
    print(json.dumps(read(sorted(sys.argv[1:])),indent=1))
