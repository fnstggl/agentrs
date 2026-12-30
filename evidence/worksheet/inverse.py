"""Count compatible ordered worksheet trees, then sample by pooled rank."""
import ctypes as ct
from functools import lru_cache
from itertools import permutations
import os

import numpy as np

PAIRS=list(permutations(range(8),2))
KINDS=("current","history")
_FIELDS=("informative_rows","stump_trials","stump_domains","halves","joins",
         "blocks","counted","bounded","returned","unrank_steps","unconstrained")


@lru_cache(maxsize=1)
def _native():
    f=ct.CDLL(os.environ["WORKSHEET_INVERSE_LIB"]).worksheet_join
    f.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]
    f.restype=ct.c_int
    return f


def candidates(x,y,limit=128,*,budget=200000):
    """Decode both mechanisms. budget limits half-tree joins per law."""
    x,y=np.asarray(x),np.asarray(y)
    if not (x.ndim==3 and x.shape[1:]==(8,8) and 1<=len(x)<=32 and y.shape==x.shape[:2]
            and x.dtype.kind in 'iu' and y.dtype.kind in 'iu' and
            0<=x.min()<=x.max()<=3 and 0<=y.min()<=y.max()<=3):
        raise ValueError("expected 1..32 worksheets and decoded integer cells in 0..3")
    if not (type(limit) is int and 1<=limit<=65536 and type(budget) is int and 1<=budget<=500000):
        raise ValueError("invalid return or join limit")
    a,b=np.ascontiguousarray(x,np.uint8),np.ascontiguousarray(y,np.uint8)
    out=np.empty((limit,16),np.uint8)
    counts=np.empty((2,len(_FIELDS)),np.int64)
    n=_native()(b.size,a.ctypes.data,b.ctypes.data,limit,budget,out.ctypes.data,counts.ctypes.data)
    if not 0<=n<=limit:
        raise RuntimeError(f"worksheet join failed with code {n}")
    models=[]
    data={}
    total=0
    for k,law in enumerate(KINDS):
        row=dict(zip(_FIELDS,counts[k].tolist(),strict=True))
        bounded=bool(row.pop("bounded"))
        total+=row["counted"]
        row.update(complete=not bounded,stop="join_limit" if bounded else "complete",
                   count=None if bounded else row["counted"])
        data[law]=row
    for record in out[:n].tolist():
        models.append((KINDS[record[0]],[list(PAIRS[i]) for i in record[1:8]],record[8:]))
    exact=all(item["complete"] for item in data.values())
    stats=dict(laws=data,models=n,counted=total,count=total if exact else None,
               complete=exact,truncated=n<total or not exact,limit=limit,
               join_limit_per_law=budget,stop="complete" if exact else "join_limit",
               sample="uniform_pooled" if exact else "uniform_counted_prefix",
               comparisons=2*56*b.size,leaf_checks=2*8*b.size)
    return models,stats
