"""Integer necessary conditions on three affine readouts of two common features."""
import numpy as np


def lower(high,low,k):
    # If at most k-1 intervals are missed, some split between the small upper
    # endpoints and the large lower endpoints must permit a common intercept.
    if k<=0:
        return 0
    top=np.sort(np.partition(high,len(high)-k)[-k:])[::-1]
    bottom=np.sort(np.partition(low,k-1)[:k])
    lo,hi=0,k
    while lo<hi:
        m=(lo+hi+1)//2
        if np.all(top[:m]>bottom[m-1::-1]):
            lo=m
        else:
            hi=m-1
    return lo


def certificate(values,limit=48,steps=900,levels=10):
    """Input is [3, positions] in units of 1/64. Allow one extra unit per mean."""
    means=np.asarray(values)
    if means.ndim!=2 or len(means)!=3 or means.dtype.kind!='i' or not (1<=levels<=16):
        raise ValueError('three integer scenarios')
    if not (-2**24<means.min()<=means.max()<2**24):
        raise ValueError('range')
    limit=min(int(limit),means.shape[1])
    scale=1<<levels
    width=2*(160*64+1)*scale
    signals=means.astype(np.int64)*scale
    used=0
    def visit(a,b,c,d,k,depth):
        nonlocal used
        if k<=0 or used>=steps:
            return 0
        used+=1
        left=np.minimum(np.minimum(a,b),np.minimum(c,d))
        right=np.maximum(np.maximum(a,b),np.maximum(c,d))+width
        proven=lower(left,right,k)
        if proven==k or depth==levels:
            return proven
        if max(np.abs(a-b).max(),np.abs(c-d).max())>max(np.abs(a-c).max(),np.abs(b-d).max()):
            ab,cd=(a+b)//2,(c+d)//2
            children=((a,ab,c,cd),(ab,b,cd,d))
        else:
            ac,bd=(a+c)//2,(b+d)//2
            children=((a,b,ac,bd),(ac,bd,c,d))
        for corners in children:
            k=min(k,visit(*corners,k,depth+1))
            if k<=proven:
                break
        return max(proven,k)
    # After changing the global sign, a normal has either all positive
    # components, or one positive and two negative components, zeros allowed.
    # Their absolute values are s, (1-s)t and (1-s)(1-t) on a square.
    for j in range(4):
        a=signals[j%3]
        b,c=[signals[q]*(1 if j==3 else -1) for q in range(3) if q!=j%3]
        limit=min(limit,visit(a,a,b,c,limit,0))
        if limit<=0:
            break
    return max(0,limit),used
