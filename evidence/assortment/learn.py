"""Differentiate a repeated residual update on public forecasts only."""
from functools import lru_cache
from itertools import permutations
import gzip,json
import numpy as np
from .records import digest,canonical,path,require

D=24
K=4


@lru_cache(None)
def grammar():
    ranks=np.array(list(permutations(range(8))),'u1')
    best=np.zeros((256,len(ranks)),dtype='u1')
    for j in reversed(range(8)):
        bit=np.left_shift(1,ranks[:,j].astype(int))
        np.copyto(best,ranks[:,j],where=(np.arange(256)[:,None]&bit)!=0)
    return ranks,best


def simulate(x,modes,ids):
    # Returns [batch, order, proposal], without looking at the recorded reply.
    top=grammar()[1]
    q=ids[:,None,:]
    last=top[x[:,:,0,None],q]
    for mask in (x[:,:,1,None],x[:,:,2,None]):
        last=np.where(modes[:,None,None] & (mask>>last),last,top[mask,q])
    return last


def tape(h):
    v=json.loads(gzip.decompress(path('practice-'+str(h)).read_bytes()))
    a=v['batches']
    require(v['h']==h and digest(canonical(a))==v['sha'] and
            [r['batch'] for r in a]==[*range(500),*range(600,605)],'practice')
    return a


def prepare(h,row):
    x=np.frombuffer(bytes.fromhex(row['x']),'u1').reshape(20,24,3)
    raw=np.frombuffer(bytes.fromhex(row['y']),'u1').reshape(20,24,8)
    require(row['before']==digest(x.tobytes()) and (raw.sum(2)==4).all(),'seal')
    c=raw[:,0].argmax(1)
    y=np.take_along_axis(raw,(c[:,None,None]+np.arange(8))%8,axis=2)/4
    modes=(y[:,2]!=y[:,3]).any(1)
    ids=np.random.default_rng([33972,h,row['batch']]).integers(40320,size=(20,512))
    choices=simulate(x[:,4:],modes,ids)
    return index(choices[:,:12]),y[:,4:16],index(choices[:,12:]),y[:,16:]


def index(a):
    b,n,_=a.shape
    return a+8*np.arange(b*n).reshape(b,n,1)


def votes(i,p):
    b,n,w=i.shape
    return np.bincount(i.ravel(),np.broadcast_to(p[:,None],(b,n,w)).ravel(),
                       minlength=b*n*8).reshape(b,n,8)


def gather(i,delta):
    return delta.ravel()[i].sum(1)


def normalize(logits):
    w=np.exp(logits-logits.max(1,keepdims=True))
    return w/w.sum(1,keepdims=True)


def project(p,grad):
    return p*(grad-(p*grad).sum(1,keepdims=True))


def initial(h):
    rng=np.random.default_rng([99320,h])
    return np.r_[rng.normal(0,.18,8*D),rng.normal(0,.02,D)]


def update(theta,i,y,steps=K):
    # A weight correction applies to every program selecting each bin.
    a=theta[:8*D].reshape(8,D)
    v=theta[8*D:]
    b,n,w=i.shape
    logits=np.zeros((b,w))
    msg=np.zeros_like(y)
    rec=[]
    for j in range(steps):
        p=normalize(logits)
        z=votes(i,p)
        if not j:
            first=z
        ratio=np.log((y+.02)/(z+.02))
        f=np.stack((y,z,first,y-z,ratio,np.full_like(z,(j+1)/K),msg,np.ones_like(y)),axis=3)
        f=f.reshape(-1,8)
        u=np.tanh(f@a)
        msg=.25*ratio+(u@v).reshape(z.shape)
        logits+=gather(i,msg)/np.sqrt(n)
        rec.append((p,z,f,u))
    return normalize(logits),rec


def objective(theta,batch,swap=False):
    i,y,q,future=batch
    p,rec=update(theta,i,y)
    # No future tally is passed to the recurrent update or the forecast.
    pred=votes(q,p)
    e=pred-(np.roll(future,1,axis=0) if swap else future)
    value=float((e**2).sum(2).mean())
    g=project(p,gather(q,e*2/(e.shape[0]*e.shape[1])))
    a=theta[:8*D].reshape(8,D)
    v=theta[8*D:]
    da=np.zeros_like(a)
    dv=np.zeros_like(v)
    carry=0.
    for prev,z,f,u in reversed(rec):
        dm=votes(i,g)/np.sqrt(i.shape[1])+carry
        vjp=dm.ravel()
        dv+=u.T@vjp
        du=np.outer(vjp,v)*(1-u*u)
        da+=f.T@du
        df=du@a.T
        carry=df[:,6].reshape(z.shape)
        dz=(df[:,1]-df[:,3]).reshape(z.shape)
        dz-=(.25*dm+df[:,4].reshape(z.shape))/(z+.02)
        g+=project(prev,gather(i,dz))
    return value,np.r_[da.ravel(),dv],pred
