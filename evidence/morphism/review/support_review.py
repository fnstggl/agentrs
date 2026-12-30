"""Identify training input directions that carry no information about later edits."""
from collections import Counter
import json
import numpy as np
import torch

if __package__:
    from . import training_review as t
else:
    import training_review as t

p = t.p


def measure():
    lo = np.full(32,np.inf)
    hi = np.full(32,-np.inf)
    work = np.zeros(6,np.int64)
    counts = Counter()
    for h in range(8):
        for start,end in p.BLOCKS:
            data = p.cached(h,(start,end),p.source())
            meta = t.public()[h,'delayed',end]
            p.check(p.fingerprint(data)==meta['slate'],'training digest')
            x,y,n = data['features'],data['labels'],data['sizes']
            work += data['counts']
            lo = np.minimum(lo,x.min(0))
            hi = np.maximum(hi,x.max(0))
            counts['empty'] += int((n==0).sum())
            counts['single'] += int((n==1).sum())
            counts['delayed_changed'] += int((y[:,0]!=y[:,1]).sum())
            counts['rows'] += len(x)
        for mode in t.MODES:
            saved = t.checkpoint(h,mode,10000)
            # The second moment is nonnegative. A zero here requires zero
            # accumulated gradient energy for this input direction.
            second = saved['optimizer']['state'][0]['exp_avg_sq']
            p.check(tuple(second.shape)==(64,32),'input layer')
            zero = torch.nonzero(second.max(0).values==0).flatten().tolist()
            p.check(zero==[3,31],'zero energy inputs')
            counts['models'] += 1
    constant = np.flatnonzero(lo==hi).tolist()
    p.check(constant==[3,30,31] and lo[3]==lo[31]==0,'constant coordinates')
    return dict(training=counts,counts=work.tolist(),constant=constant,values=lo[constant].tolist(),
                zero_energy=zero)


if __name__=='__main__':
    print(json.dumps(measure(),sort_keys=True))
