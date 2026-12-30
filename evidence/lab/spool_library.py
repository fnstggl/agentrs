"""Every complete one- or two-slot wiring under demonstrated writes."""
import numpy as np
from itertools import product
from time import process_time_ns
from .spool import start

def solve(d):
    t=process_time_ns()
    labels,(root,)=start(d)
    bank=[]
    keys=[j for j,v in enumerate(root) if v is None]
    assert len(keys)==2
    for n in (1,2):
        for v in product(range(-3,n),repeat=2+4*(n-1)):
            r=list(root)
            r[keys[0]],r[keys[1]]=v[:2]
            bank.append((tuple(r),) if n==1 else (tuple(r),v[2:]))
    # Score the actually calibrated predicted symbols, then refit for grading.
    ref=np.array([m if len(m)==2 else m+((0,)*4,) for m in bank],dtype=np.int16)
    ix=np.arange(len(bank))
    errors=np.zeros(len(bank),dtype=np.int16)
    for w,y in d:
        state=np.zeros((len(bank),5),dtype=np.int16)
        state[:,2:]=[2,1,0]
        for a,z in zip(w,y[1:],strict=True):
            state[:,:2]=state[ix[:,None],ref[:,:,a]]
            errors+=(state[:,0]!=labels.index(z))
    i=int(errors.argmin())
    return bank[i],dict(cpu_ns=process_time_ns()-t,attempted=len(bank),rejected=len(bank)-1,
                        misses=int(errors[i]),ties=int(sum(errors==errors[i])))
