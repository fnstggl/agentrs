"""Local examiner. No raw field, mechanism or seed crosses the device."""
import numpy as np
from scipy.ndimage import gaussian_filter
from .port import OPEN,DELTA,legal,check


def install(g,k):
    rng=np.random.default_rng(g)
    surface=gaussian_filter(rng.standard_normal((24,24)),1.5,mode='wrap',truncate=4.)
    key=int(rng.integers(4))
    s=1-2*int(rng.integers(2))
    if k in ('Flat','Flip'):
        return 'flat',None,1 if k=='Flat' else -1
    if k=='Key':
        return 'key',key,s
    check(k in ('Lag','Run'))
    return k.lower(),(surface>=0).astype(np.int8),s


def measure(env,w):
    mode,feature,sign=env
    legal(w,len(w)-1)
    if mode=='flat':
        return [sign]*(len(w)-1)
    if mode=='key':
        return [sign*(1+int(t==feature)) for t in w[1:]]
    r,c=divmod(w[0],24)
    trace=[int(feature[r,c])]
    out=[]
    for t,cmd in enumerate(w[1:],1):
        if t==1 or w[t-1]!=cmd:
            start=t-1
        dy,dx=DELTA[cmd]
        r,c=(r+dy)%24,(c+dx)%24
        trace.append(int(feature[r,c]))
        ref={'lag':max(0,t-2),'run':start,'edge':t-1,'start':0}[mode]
        out.append(sign*(1+int(trace[-1]!=trace[ref])))
    return out


def device(env,limit=32):
    count=0
    def submit(w):
        nonlocal count
        legal(w)
        check(count<limit and (w==OPEN[count] if count<2 else w[1]!=4))
        count+=1
        return measure(env,w)
    return submit


def goals(g):
    rng=np.random.default_rng(g+100000)
    words=[]
    for j in range(128):
        start=int(rng.integers(576))
        if j<64:
            moves=rng.integers(4,size=24).tolist()
        else:
            moves=[int(rng.integers(4))]
            for _ in range(23):
                moves.append(moves[-1] if rng.random()<.75 else int(rng.integers(4)))
        words.append([start]+moves)
    return words
