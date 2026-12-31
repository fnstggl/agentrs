"""Learn the joint consequence of a permutation edit and a temporal edit."""
from ctypes import CDLL,c_int,c_void_p
from functools import lru_cache
from itertools import permutations
import numpy as np
from . import search
from .records import CACHE,require,digest

ROUTES=np.array(list(permutations(range(5))),np.int32)
OTHERS=np.array([[k for k in range(5) if j!=k] for j in range(5)])
# Legal counterfactuals at one output. Rotate through alternative destinations.
EDITS=np.array([(j,k,t) for j in range(5) for k in range(5) if j!=k for t in range(5)])


@lru_cache
def native():
    c=CDLL(str(CACHE/'local.so'))
    c.batch.argtypes=[c_int]*3+[c_void_p]*3
    c.batch.restype=None
    return c


def simulate(a,x):
    require(a.dtype.kind=='i' and x.dtype.kind=='i' and a.ndim==3 and x.ndim==3 and
            a.shape[0]==x.shape[0]>0 and a.shape[2]==86 and x.shape[2]==6 and
            a.shape[1]>0 and a.min()>=0 and a.max()<=4 and a[:,:,0].max()<=3 and
            1<=x.shape[1]<=32 and x.min()>=0 and x.max()<8192 and
            a.size+x.size*a.shape[1]<=16000000,'batch size')
    a=np.ascontiguousarray(a,np.int32)
    x=np.ascontiguousarray(x,np.int32)
    z=np.empty((*a.shape[:2],*x.shape[1:]),np.int32)
    native().batch(*a.shape[:2],x.shape[1],a.ctypes.data,x.ctypes.data,z.ctypes.data)
    return z.reshape(*a.shape[:2],-1)


def heads(z,y):
    p=y.reshape(len(y),1,-1)
    za=z.mean(2,keepdims=True)
    ya=p.mean(2,keepdims=True)
    u=z-za
    var=np.sum(u*u,axis=2,keepdims=True)
    slope=np.sum(u*(p-ya),axis=2,keepdims=True)/np.where(var,var,1)
    return slope,ya-slope*za


def initial(r,x,y,n=128):
    b=len(x)
    a=np.zeros((b,n,86),np.int32)
    a[:,:,0]=2+np.arange(n)%2
    a[:,:,1:6]=ROUTES[r.integers(120,size=(b,n))]
    a[:,:,6:11]=r.integers(1,4,size=(b,n,5))
    a[:,:,11:81]=np.tile(a[:,:,1:11],7)
    a[:,:,81:]=(np.arange(5)+r.integers(1,5,size=(b,n,5)))%5
    a[:,::2,81:]=0
    z=simulate(a,x)
    g,c=heads(z,y)
    err=((g*z+c-y.reshape(b,1,-1))**2).sum(2)
    pick=err.argmin(1)
    return a[np.arange(b),pick],dict(hypotheses=digest(a.tobytes()),scores=digest(err.tobytes()),
                                    selection=pick.tolist())


def compose(a,actions):
    """Columns are preset, destination, other channel, type of second edit."""
    p,j,k,t=np.moveaxis(actions,2,0)
    b,n=j.shape
    g=np.arange(b)[:,None]
    src=1+10*p+j
    dst=1+10*p+k
    lag=t>=2
    require((a[:,0]>=2).all() and ((a[:,0,None]==3)|~lag).all(),'tap unavailable')
    target=np.where(lag,81+j,5+src)
    old=a[g,target]
    tap=((old-j)%5-1+t-1)%4
    follow=np.where(lag,(j+1+tap)%5,(old+t)%3+1)
    require((follow!=old).all(),'unchanged')
    block=np.broadcast_to(a[:,None],(b,1+3*n,86)).copy()
    for h in (0,1,2):
        idx=np.arange(n)+1+n*h
        if h!=1:
            block[g,idx,src]=a[g,dst]
            block[g,idx,dst]=a[g,src]
        if h!=0:
            block[g,idx,target]=follow
    return block


def errors(err):
    return np.maximum(0.,1.-np.abs(err)/8)


def describe(block,actions,x,y,future):
    z=simulate(block,x)
    g,b=heads(z,y)
    pred=z*g+b
    later=simulate(block,future)*g+b
    q=y.reshape(len(y),1,-1)
    e=pred-q
    # Exclude the two openings from evidence counts, keep them in head fitting.
    shift=z[:,:,12:]-z[:,:1,12:]
    hit=shift!=0
    denom=np.maximum(1,hit.sum(2))
    loss=(e**2).mean(2)
    utility=errors(e).mean(2)
    paid=utility-utility[:,:1]
    change=loss[:,:1]-loss
    diff=np.abs(later-later[:,:1])
    base=loss[:,:1]+np.zeros_like(loss)
    mb=np.abs(g[:,:,0])
    trail=block[:,:,0]==3
    fields=[np.ones_like(loss),trail,mb,mb-mb[:,:1],np.abs(b[:,:,0])/4,
            np.log1p(base),np.log1p(loss),np.log1p(base)-np.log1p(loss),
            paid*10,np.sign(change)*np.log1p(abs(change)),
            (abs(shift).sum(2)/denom)/4,hit.mean(2),np.log1p(denom),
            (hit*(abs(e[:,:1,12:])-abs(e[:,:,12:]))).sum(2)/denom,
            diff.mean(2),diff.max(2)/4,((e**2)>4.).mean(2)]
    for k in (7,8,9,13,14):
        fields.extend([fields[k]*fields[j] for j in (1,5,11,14)])
    f=np.stack(fields,axis=2).astype('f8')
    i,j,h=np.split(f[:,1:],3,axis=1)
    u,v,w=np.split(shift[:,1:],3,axis=1)
    tap=actions[:,:,3]>=2
    pair=np.concatenate([h,i,j,np.stack([tap,(w!=u+v).mean(2),
            ((u!=0)&(v!=0)).mean(2),((w==0)&(u!=0)).mean(2),
            ((w!=0)&(u==0)&(v==0)).mean(2),h[:,:,8]-i[:,:,8]-j[:,:,8],
            i[:,:,8]*j[:,:,8],(h[:,:,13]-i[:,:,13]-j[:,:,13])],axis=2)],axis=2)
    return dict(pair=pair,one=i,two=j,paid=h[:,:,8]/10,reduction=change[:,1+2*i.shape[1]:],
                loss=loss,head=np.concatenate([g,b],axis=2),pred=pred,later=later)


def targets(forecast,reply):
    q=errors(forecast-reply.reshape(len(reply),1,-1)).mean(2)
    return q[:,0],np.split(q[:,1:]-q[:,:1],3,axis=1)


def accumulate(stats,f,t,swap):
    result={}
    for m,index,other in [('joint',2,'pair'),('one',0,'one'),('two',1,'two')]:
        a=f[other].reshape(-1,f[other].shape[-1])
        b=np.stack([t[index].ravel(),swap[index].ravel()],axis=1)
        key='joint' if m=='joint' else 'single'
        h=np.column_stack([a.T@a,a.T@b])
        result[key]=result.get(key,stats.get(key,0))+h
    return result


def coefficients(stats):
    return {k:np.linalg.solve(v[:,:-2]+np.eye(len(v))*3.,v[:,-2:]) for k,v in stats.items()}


def estimates(params,f):
    z=f['pair']@params['joint']
    marginal=(f['one']+f['two'])@params['single']
    return dict(learned=z[:,:,0],shuffled=z[:,:,1],marginal=marginal[:,:,0],paid=f['paid'],
                likelihood=f['reduction'])


def choose(score):
    # The original graph wins ties.
    return np.column_stack([np.zeros(len(score)),np.round(score,12)]).argmax(1)
