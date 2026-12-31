"""Directional derivatives and slot relabeling at fixed validation snapshots."""
from pathlib import Path
from collections import Counter
import math
import sys
import numpy as np
if __package__:
    from . import council_numpy as model
else:
    import council_numpy as model
p=model.p


def compare(theta,batch,rng,step=1.e-5):
    baseline=model.evaluate(theta,*batch,gradient=True)
    direction={k:rng.standard_normal(np.shape(v)) for k,v in sorted(theta.items())}
    size=math.sqrt(sum(np.sum(z*z) for z in direction.values()))
    direction={k:v/size for k,v in direction.items()}
    def nearby(amount):
        weights={k:v+amount*direction[k] for k,v in theta.items()}
        return model.evaluate(weights,*batch)['scores']['joint']
    central=(nearby(step)-nearby(-step))/(2*step)
    slope=sum(np.sum(direction[k]*v) for k,v in baseline['grad'].items())
    mismatch=abs(float(central-slope))
    p.check(mismatch<1.e-7,'derivative')
    # Renaming all active roles must permute the map and preserve policy.
    x,pair,label,rate=batch
    perm=np.r_[0,1+rng.permutation(12)]
    renamed=(x[:,perm][:,:,perm],np.argsort(perm)[pair],label,rate)
    rerun=model.evaluate(theta,*renamed)
    residual=max(float(np.max(abs(rerun[k]-baseline[k]))) for k in ('tested','route'))
    p.check(residual<1.e-10,'relabeling')
    return dict(slope=float(slope),central=float(central),difference=mismatch,permutation=residual)


def audit(folder):
    ledger=p.archive(folder/'practice.json.gz')
    states=p.archive(folder/'theta.json.gz')
    rng=np.random.default_rng(5282099)
    values=[]
    for h,group in enumerate(states):
        examples=[p.generated(h,i)[0] for i in range(1000,1064)]
        p.check(ledger[2*h+1]['sha']==p.digest(examples),'validation')
        batch=(model.features(examples)[-1],*model.targets(examples))
        for item in group['models']:
            values.append(compare(item['theta'],batch,rng))
    return dict(models=len(values),digest=p.digest(values),
                max_directional=max(v['difference'] for v in values),
                max_permutation=max(v['permutation'] for v in values),
                min_abs_slope=min(abs(v['slope']) for v in values))


if __name__=='__main__':
    print(p.canonical(audit(Path(sys.argv[1]) if len(sys.argv)>1 else Path('council'))).decode())
