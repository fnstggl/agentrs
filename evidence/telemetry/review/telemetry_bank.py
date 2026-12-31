"""Regenerate pre-choice structural particle counts from the shared sampler."""
from collections import Counter
import ctypes as ct
import gzip
from pathlib import Path
import sys
if __package__:
    from . import telemetry_orders as orders
else:
    import telemetry_orders as orders
s=orders.s


def make(lib,folder,only=None):
    f=ct.CDLL(str(Path(lib).resolve())).copy_belief
    ptr=ct.POINTER(ct.c_int)
    f.argtypes=[ct.c_int,ptr,ptr,ptr,ct.c_int]
    f.restype=ct.c_int
    banks={}
    for tape in s.read(folder,'tapes-rival').values():
        x,y=orders.verify(tape)
        for i in range(2,32):
            prefix=s.sha([x[:i],y[:i]])
            if prefix in banks or (only is not None and prefix!=only):
                continue
            vector=ct.c_int*(8*i)
            data=(ct.c_int*(448*18))()
            err=f(i,vector(*s.flatten(x[:i])),vector(*s.flatten(y[:i])),data,len(data))
            s.require(err==0,'sampler bridge')
            mult=Counter((bool(data[j]),tuple(data[j+2:j+2+data[j+1]])) for j in range(0,len(data),18))
            banks[prefix]=[[u,v,m] for (u,v),m in sorted(mult.items())]
    return banks


if __name__=='__main__':
    lib,out,*rest=sys.argv[1:]
    root=Path(rest[0]) if rest else Path('telemetry')
    result=make(lib,root)
    raw=s.canonical(result)
    Path(out).write_bytes(gzip.compress(raw,mtime=0))
    print(len(result),s.sha(raw))
