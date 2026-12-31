"""Three investigators. The third can integrate over every offered single-channel test."""
import sys
import numpy as np
from .port import OPEN,GAINS,MODES,history,price,word
from .records import read,archive,require,measure,digest,canonical

BUYERS=('uniform','cycle','info')
# The final block combines Keep and Invert with equal slopes a priori.
FAMILIES=(*MODES,MODES[0])
CAL=[(a,b) for a in (40,50,60) for b in (-34,34)]
MASS=np.array([.2,.1,.1,.1,.1,.4])


def patterns():
    return [[1]*8,[0]*8,[3]*8,[2]*8,[1,0]*4,[3,2]*4,
            [5,0]*4,[5,1]*4,[5,2]*4,[5,3]*4,[4,1,3,2,5,0,2,3],
            [5,5,0,0,0,1,1,1],[4,0,2,3,3,5,1,2],[0,1,3,5,3,2,0,1],
            [2,4,1,1,3,3,3,3],[3,5,0,0,2,2,2,2]]


def inflate(t,j):
    return [(4*j+u if u<4 else 28+u) for u in t]


def chance(t):
    # Inputs 0..3 reference the unknown connector, 4..7 the anchor.
    val=np.array(GAINS)[None,:]
    r=np.array([r for m,r in FAMILIES])[:,None]
    flag=np.array([m=='flux' for m,r in FAMILIES])[:,None]
    z=np.zeros((len(FAMILIES),4),dtype=np.int64)
    scores=[]
    for v in t:
        e=(2*(v%2)-1)*(4 if v>=4 else val)
        alt=flag & bool(v&2)
        num=np.where(alt,5*z*(r+e),32*(5*r*z+160*e))
        den=np.where(alt,25+r*e,800+r*e*z)
        z=np.sign(num)*((2*np.abs(num)+den)//(2*den))
        scores.append(z)
    z=np.stack(scores,axis=-1)
    a,b=np.array(CAL).T
    return (a[None,:,None,None]*32+b[None,:,None,None]*z[:,None,:,:])/3200


def entropy(p):
    return -(p*np.log(p)+(1-p)*np.log1p(-p))


def initial():
    cond=np.full((8,len(FAMILIES),6,4),.25)
    cond[:,-1]=[0.,0.,0.,1.]
    return np.broadcast_to(MASS[:,None]/6,(len(FAMILIES),6)).copy(),cond


def update(state,p,y,j):
    mass,cond=state
    like=np.prod(np.where(np.asarray(y),p,1-p),axis=-1)
    weights=like*cond[j]
    post=weights.sum(-1)
    mass*=post
    mass/=mass.sum()
    cond[j]=weights/post[...,None]
    require(np.isfinite(mass).all() and np.allclose(cond.sum(-1),1),'probabilities')


def select(state,bank,noise,n,method):
    mass,cond=state
    joint=mass[None,:,:,None]*cond
    if n<2:
        j=0
        t=[4+n]*8
        p=chance(t)
        avg=(joint[j,...,None]*p).sum(axis=(0,1,2))
        gain=[]
        x=OPEN[n].copy()
    else:
        flat=joint.reshape(8,-1)
        mean=flat@bank.reshape(len(bank),-1,8).transpose(1,0,2).reshape(flat.shape[1],-1)
        mean=mean.reshape(8,len(bank),8)
        value=entropy(mean).sum(-1)-flat@noise
        if method=='cycle':
            j=(n-2)%8
            h=(11,10,12,13)[(n-2)//8]
        else:
            require(method=='info','method')
            j,h=map(int,np.unravel_index(value.argmax(),value.shape))
        p=bank[h]
        avg=mean[j,h]
        gain=value.tolist()
        x=inflate(patterns()[h],j)
    info=dict(connector=j,forecast=avg.tolist(),gain=gain,mass=mass.sum(1).tolist(),
        before=digest(mass.tobytes()+cond.tobytes()))
    return x,info,j,p


def buy(method,reply):
    require(method in BUYERS,'method')
    rng=np.random.default_rng(379614)
    x,y,logbook=[],[],[]
    if method!='uniform':
        state=initial()
        p=np.array([chance(q) for q in patterns()])
        h=entropy(p).sum(-1).reshape(len(p),-1).T.copy()
    for n in range(32):
        if method=='uniform':
            w=OPEN[n].copy() if n<2 else rng.integers(36,size=8).tolist()
            row=dict(forecast=[.5]*8)
        else:
            w,row,j,m=select(state,p,h,n,method)
        word(w)
        seal=digest(canonical([len(x),w,row]))
        a=reply(w.copy())
        x.append(w)
        y.append(a)
        if method!='uniform':
            update(state,m,a,j)
            row['after']=digest(state[0].tobytes()+state[1].tobytes())
        logbook.append(dict(detail=row,seal=seal,answer=digest(canonical(a))))
    history(x,y,32)
    return dict(x=x,y=y,sha=digest(canonical([x,y])),orders=logbook,prices={str(n):price(n) for n in (16,32)})


def unit(g,k,b):
    from .host import device
    results,c=measure(buy,b,device(g,k))
    return dict(g=g,k=k,cost=c,**results)


def replay(t,b):
    i=0
    def answer(w):
        nonlocal i
        require(w==t['x'][i],'order')
        i+=1
        return t['y'][i-1].copy()
    v,c=measure(buy,b,answer)
    require(i==32 and all(t[j]==q for j,q in v.items()),'replay')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],cost=c,seal=digest(canonical(v)),actions=0)


if __name__=='__main__':
    for b in sys.argv[1:] or BUYERS:
        archive('tapes-'+b,lambda g,k:unit(g,k,b))
        t=read('tapes-'+b)
        archive('check-'+b,lambda g,k:replay(t[g,k],b))
