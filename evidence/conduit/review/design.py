"""Paid batched recovery of positive route certificates and restricted inference."""
import ctypes as ct
from functools import lru_cache
import os

NAMES=('mode','nroutes','queries','groups','decoded','negatives','filterchecks',
       'probe_options','probe_rows','probes','scouts','unresolved','evals','steps',
       'improved','accepted','restarts','errors','candidate_bits','picks')
OPEN=([0]*8,[1<<i for i in range(8)])
P=ct.POINTER(ct.c_int)
L=ct.POINTER(ct.c_longlong)

@lru_cache(None)
def _library():
    lib=ct.CDLL(os.environ.get('CONDUIT_DESIGN_LIB','work/.cache/conduit/design.so'))
    lib.call_route.argtypes=[ct.c_int,P,P,P,L,P]
    lib.call_route.restype=None
    lib.route_solve.argtypes=[ct.c_int,P,P,P,L]
    lib.route_solve.restype=None
    return lib


def _array(z,n,top):
    if len(z)!=n or any(len(row)!=8 for row in z):
        raise ValueError('eight ticks')
    v=[a for row in z for a in row]
    if any(type(a) is not int or not 0<=a<top for a in v):
        raise ValueError('bad tape')
    return (ct.c_int*(8*n))(*v)


def _call(x,y):
    n=len(x)
    if not 2<=n<=32 or list(x[:2])!=list(OPEN):
        raise ValueError('openings')
    a,b=_array(x,n,1<<30),_array(y,n,2)
    z=(ct.c_int*8)()
    w=(ct.c_longlong*20)()
    u=(ct.c_int*156)()
    _library().call_route(n,a,b,z,w,u)
    q=dict(zip(NAMES,w))
    return list(z),dict(work=q,patterns=u[:8],pairs=u[8:16],
                        bank=[u[28+i*2:30+i*2] for i in range(q['restarts'])],
                        proved=[u[16+j*2:18+j*2] for j in range(q['nroutes'])])


def design(ask):
    """Run the full policy, recording proposals before their paid response."""
    x,y,events=[],[],[]
    for i in range(32):
        if i<2:
            z,q=list(OPEN[i]),{}
        else:
            z,q=_call(x,y)
        x.append(list(z))
        events.append(q)
        y.append(list(ask(z)))
    _array(y,32,2)
    work={k:sum(f['work'][k] for f in events[2:]) for k in
          ('groups','decoded','filterchecks','probe_options','probe_rows','probes','scouts','evals','steps','improved','accepted','restarts','picks')}
    return dict(x=x,y=y,work=work,events=events)


def solve_counted(x,y):
    """Cold fit on an ordered tape with this policy’s third all-open frame."""
    n=len(x)
    if n not in (16,32) or list(x[:2])!=list(OPEN) or len(x[2])!=8 or x[2][0]!=(1<<30)-1:
        raise ValueError('opening or cap')
    a,b=_array(x,n,1<<30),_array(y,n,2)
    w=(ct.c_longlong*20)()
    z=(ct.c_int*43)()
    _library().route_solve(n,a,b,z,w)
    mode=z[0]
    wiring=z[1:31] if mode else [z[1]]
    if mode not in (0,1,2) or (mode and sorted(wiring)!=list(range(30))):
        raise ValueError('routing')
    work=dict(zip(NAMES,w))
    work['proved']=[z[31+2*i:33+2*i] for i in range(work['nroutes'])]
    work['synthetic_frames']=1024 if mode else 0
    work['synthetic_votes']=work['restarts']*work['synthetic_frames']
    return [mode,wiring],work


def solve(x,y):
    return solve_counted(x,y)[0]
