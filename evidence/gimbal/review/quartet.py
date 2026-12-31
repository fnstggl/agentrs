"""A four-way bound on any common ternary score with independent affine heads."""
import time,json
from itertools import product
import numpy as np
if __package__:
    from .gimbal_math import lines,matrix,prefix
else:
    from gimbal_math import lines,matrix,prefix


def atom_counts(h,mode):
    s,t,untouched,a,goals=prefix(h,mode)
    one=[mode,s[1],s[2].copy(),s[3].copy()]
    two=[mode,t[1],t[2].copy(),t[3].copy()]
    for k in untouched[::2]:
        for q in [one,two]:
            for bits in q[2:]:
                if bits:
                    bits[k-1]^=1
    values=[np.concatenate([matrix(v,w).ravel() for w in goals]) for v in [s,t,one,two]]
    idx=sum(3**(3-i)*(z+1) for i,z in enumerate(values))
    return np.bincount(idx,minlength=81),a


def bound(counts,a):
    # Exact minimization of per-tick sum of clipped absolute errors, in blocks.
    # Use min(a,1) to scale all residuals from the anchor |a|=1.
    points=np.asarray(list(product((-1,0,1),repeat=4)))
    l=np.rint(2*lines()).astype('i2')
    options=np.asarray(list(product(range(len(l)),repeat=4)))
    err=np.abs(l[:,:,None]-np.array([-2,0,2],dtype='i2'))
    loss=np.minimum(4,err)
    out=np.full(len(counts),np.inf)
    for i in range(0,len(options),512):
        o=options[i:i+512]
        z=sum(loss[o[:,k,None],:,points[None,:,k]+1] for k in range(4))
        w=z.min(axis=2).astype('f8')
        best=(w@counts.T).min(axis=0)
        out=np.minimum(out,best)
    return 1-np.minimum(a,1.)*out/(16*counts.sum(axis=1))


if __name__=='__main__':
    start=time.process_time()
    sets=[atom_counts(h,mode) for mode in (2,3) for h in range(32)]
    counts,a=map(np.array,zip(*sets))
    values=bound(counts,a).reshape(2,32)
    print(json.dumps(dict(frame=values[0].tolist(),clutch=values[1].tolist(),
                          mean=values.mean(1).tolist(),seconds=time.process_time()-start)))
