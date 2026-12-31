"""Independent balanced-partition factor beam and predictive projection."""
import ctypes as ct
from functools import lru_cache
import math
import os

import numpy as np

OPEN=[[0]*6,[7]*6]
COUNT=math.factorial(28)//(math.factorial(7)**4*24)
FIELDS=('local_assignments','marginals','beam_parents','factor_lookups','branches',
        'full','dropped','omitted_lower','complete_walks')
SIMPLE=np.zeros((28,30),'i4')
SIMPLE[1:,0]=1
SIMPLE[:,1]=np.arange(28)
RATIO=math.log(19.)


@lru_cache(None)
def native():
    q=ct.CDLL(os.environ.get('PAGES_RIVAL_LIB','work/.cache/pages/rival.so'))
    ptr,num=ct.c_void_p,ct.c_int
    q.infer.argtypes=[num,ptr,ptr]+[num]*6+[ptr,ptr]
    q.infer.restype=num
    q.visible.argtypes=[num]*3+[ptr]*3
    q.visible.restype=None
    q.questions.argtypes=[num]*2+[ptr]*4
    q.questions.restype=None
    return q


def checked(x,y):
    if (type(x)is not list or type(y)is not list or len(x)!=len(y)
            or not 2<=len(x)<=32 or x[:2]!=OPEN):
        raise ValueError('prefix')
    for seq,m in ((x,224),(y,2)):
        if any(type(row)is not list or len(row)!=6 or
               any(type(p)is not int or not 0<=p<m for p in row) for row in seq):
            raise ValueError('tape')
    return np.array(x,'i4'),np.array(y,'i4')


def spec(item):
    law,marker=map(int,item[:2])
    if law<2:
        return [law,marker,[]]
    groups=sorted(np.flatnonzero(item[2:]==c).tolist()for c in range(4))
    if not all(len(g)==7 for g in groups):
        raise ValueError('color capacity')
    return [law,0,groups]


def predict(models,x):
    v=np.ascontiguousarray(models,'i4')
    u=np.ascontiguousarray(x,'i4')
    if (u.ndim!=2 or not u.size or v.shape!=(len(v),30) or not len(v)
            or u.min()<0 or u.max()>=224 or u.size*len(v)>50000000):
        raise ValueError('simulation')
    a=np.empty((len(v),*u.shape),'u1')
    native().visible(len(v),*u.shape,v.ctypes.data,u.ctypes.data,a.ctypes.data)
    return a


def errors(raw,y):
    direct=np.count_nonzero(raw!=y,axis=(1,2))
    return np.column_stack([direct,y.size-direct])


def weights(models,e):
    p=np.choose(models[:,0],(.2,.1/27,.1/COUNT,.1/COUNT))
    score=np.log(p)[:,None]-RATIO*e
    w=np.exp(score-score.max())
    return w/w.sum()


def beam(x,y,sign,law,runs,width,limit):
    if (sign not in (0,1)or law not in (2,3)or not 1<=runs<=8 or
            not 1<=limit<=width<=150000 or not 2<=len(x)<=32 or
            any(a.dtype!=np.int32 or not a.flags.c_contiguous or a.shape!=(len(x),6)
                for a in (x,y)) or x.min()<0 or x.max()>223 or y.min()<0 or y.max()>1):
        raise ValueError('beam')
    dst=np.zeros((runs*limit,29),'i4')
    meter=np.zeros(9,'u8')
    n=native().infer(len(x),x.ctypes.data,y.ctypes.data,int(sign),law,runs,width,
                     limit,861201,dst.ctypes.data,meter.ctypes.data)
    rows=dst[:n]
    if n<=0 or not np.all(np.sort(rows[:,1:],axis=1)==np.arange(28)):
        raise ValueError('partition')
    arr=np.zeros((n,30),'i4')
    arr[:,0]=law
    arr[:,2:]=rows[:,1:].argsort(axis=1)//7
    scores=errors(predict(arr,x),y)[:,sign]
    if not np.array_equal(scores,rows[:,0]):
        raise ValueError('native error')
    w=dict(zip(FIELDS,meter.tolist(),strict=True))
    w.update(mode=law,sign=int(sign),runs=runs,width=width,limit=limit,
             best=int(scores.min()),retained=n,checked=n*x.size)
    return arr,w


def fit(x,y,budget):
    a,b=checked(x,y)
    lag=predict(SIMPLE,a)
    simple=errors(lag,b)
    # Opening orders and first blocks have common predictions.
    forced=np.zeros_like(b,dtype=bool)
    forced[:2]=True
    forced[:,0]=True
    paid=b[forced]
    base=lag[0][forced]
    flip=int(np.count_nonzero(base!=paid))
    common=[flip,base.size-flip]
    signs=[int(np.argmin(common))]
    if abs(common[0]-common[1])<5:
        signs=[0,1]
    stop=int(simple.min())*10<=a.size
    work=dict(stop=stop,simple=simple.tolist(),initial=common,search=[],
              simple_ticks=int(lag.size))
    members=[SIMPLE]
    if not stop:
        for sign in signs:
            for law in (2,3):
                runs,width,limit=budget
                if len(signs)>1:
                    runs=max(1,runs//2)
                options,c=beam(a,b,sign,law,runs,width,limit)
                members.append(options)
                work['search'].append(c)
    m=np.vstack(members)
    if not stop:
        alt=m[28:].copy()
        alt[:,0]=5-alt[:,0]
        m=np.unique(np.vstack((m,alt)),axis=0)
    e=errors(predict(m,a),b)
    work['members']=len(m)
    work['ticks']=int(a.size*len(m))
    # Any omitted partition is outside every beam at its sign and mode.
    lower=[c['omitted_lower']for c in work['search']]
    lower.extend(common[j]for j in (0,1) if j not in signs or stop)
    work['outside_lb']=min(lower)
    work['least_complete']=int(e.min())<min(lower)
    return m,e,work


def exchange(row):
    i,j=np.triu_indices(28,1)
    use=row[i+2]!=row[j+2]
    i,j=i[use]+2,j[use]+2
    m=np.tile(row,(len(i),1))
    idx=np.arange(len(i))
    m[idx,i],m[idx,j]=row[j],row[i]
    return m


def project(m,e,p,a,b):
    head=e.argmin(1)
    top,pol=map(int,np.unravel_index(p.argmax(),p.shape))
    if p[top,pol]>=.5 and head[top]==pol:
        return m[top],dict(dominant=True,medoid=spec(m[top]),synthetic_ticks=0,exchange_trials=0)
    rng=np.random.default_rng(446224)
    z=rng.integers(224,size=(64,24))
    repeat=rng.random((32,24))<.60
    for j in range(1,24):
        z[32:,j]=np.where(repeat[:,j],8*(z[32:,j-1]//8)+z[32:,j]%8,z[32:,j])
    def sign(rows):
        return (2.*predict(rows,z)[:,:,1:]-1).reshape(len(rows),-1)
    raw=sign(m)
    vote=(p[:,0]-p[:,1])@raw
    gain=(raw@vote)*(1-2*head)
    med=int(gain.argmax())
    best=m[med]
    score=float(gain[med])
    trials=0
    # Refine one strong member of each topology by full two-style exchanges.
    for law in (2,3):
        ix=np.flatnonzero(m[:,0]==law)
        if not len(ix):
            continue
        start=int(ix[gain[ix].argmax()])
        row=m[start]
        current=float(gain[start])
        for _ in range(3):
            opts=exchange(row)
            flips=errors(predict(opts,a),b).argmin(1)
            trials+=len(opts)
            v=(sign(opts)@vote)*(1-2*flips)
            k=int(v.argmax())
            if v[k]<=current+1.e-9:
                break
            row=opts[k]
            current=float(v[k])
            if current>score+1.e-9:
                best,score=row,current
    return best,dict(dominant=False,medoid=spec(m[med]),exchange_trials=trials,
        synthetic_ticks=int((trials+len(m))*z.size),exchange_paid_ticks=int(trials*a.size),
        forecast=[float(.5+.5*v/len(vote))for v in (gain[med],score,np.abs(vote).sum())])


def solve(x,y):
    if len(x)not in (16,32):
        raise ValueError('deadline')
    m,e,work=fit(x,y,(4,49152,256))
    a,b=checked(x,y)
    p=weights(m,e)
    item,stats=project(m,e,p,a,b)
    score=errors(predict(item[None],a),b)[0]
    work.update(stats,peak=spec(m[int(e.argmin()//2)]),min_error=int(e.min()),
                ties=int(np.sum(e.min(1)==e.min())),selected=score.tolist(),
                mode_mass=[float(p[m[:,0]==law].sum()) for law in range(4)],
                final_ticks=int(b.size))
    return spec(item),work


def buyer(ask):
    if __package__:
        from .rival_buyer import run
    else:
        from rival_buyer import run
    return run(ask)
