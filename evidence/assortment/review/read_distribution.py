"""Independent public-observation readback and tied residual update."""
import argparse
from functools import lru_cache
from hashlib import sha256
from math import factorial
from pathlib import Path
import gzip
import json
import sys
import time
import numpy as np

TRAIN=tuple(range(500))
VALID=tuple(range(600,605))


def check(value,reason):
    if not value:
        raise ValueError(reason)


def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def digest(blob):
    if isinstance(blob,np.ndarray):
        blob=blob.tobytes()
    return sha256(blob if isinstance(blob,bytes) else canonical(blob)).hexdigest()


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def paid(rows,h):
    check(rows['h']==h and rows['sha']==digest(rows['batches']),'history commitment')
    check(tuple(t['batch'] for t in rows['batches'])==TRAIN+VALID,'batch ranges')
    n=20*len(rows['batches'])
    check((rows['episodes'],rows['orders'],rows['moves'],rows['settings'],rows['bins'])==
          (n,n*24,n*120,n*576,n*192),'practice charge')
    check(all(t>=0 and np.isfinite(t) for t in rows['cost'].values()),'cost')
    return rows['batches']


def generate(h,b):
    # Use a separate permutation per voter and item-wise priority lookups.
    r=np.random.default_rng([823191,h,b])
    order=np.stack([r.permutation(8) for _ in range(80)]).reshape(20,4,8)
    sticky=r.integers(2,size=20).astype(bool)
    offset=r.integers(8,size=20)
    x=np.empty((20,24,3),np.uint8)
    x[:,:4]=[[1,1,1],[2,2,2],[1,1,255],[2,2,255]]
    x[:,4:]=r.integers(1,256,size=(20,20,3))
    rank=order.argsort(-1)
    choice=np.zeros((20,24,4),int)
    for i,mask in enumerate(x.transpose(2,0,1)):
        offered=mask[:,:,None]&(1<<np.arange(8))
        top=np.where(offered[:,:,None,:],rank[:,None],9).argmin(3)
        take=(mask[:,:,None]&(1<<choice))==0
        choice=np.where(take|~sticky[:,None,None]|(i==0),top,choice)
    correct=np.eye(8,dtype='u1')[(choice+offset[:,None,None])%8].sum(2,dtype='u1')
    return x,correct


@lru_cache(None)
def direct_table():
    # Unrank permutations by factorial digits, independently of the enumerator.
    k=np.arange(factorial(8))
    left=np.tile(np.arange(8,dtype='u1'),(len(k),1))
    row=np.arange(len(k))
    priority=np.zeros((len(k),8),np.uint8)
    for p in range(8):
        digit,k=np.divmod(k,factorial(7-p))
        priority[row,left[row,digit]]=p
        left=left[np.arange(8-p)[None,:]!=digit[:,None]].reshape(len(k),7-p)
    table=np.zeros((len(k),256),dtype='u1')
    for menu in range(1,256):
        offered=menu>>np.arange(8)&1
        table[:,menu]=np.where(offered,priority,np.uint8(9)).argmin(1)
    return np.ascontiguousarray(table.T)


def outcomes(table,x,sticky,ids):
    n=x.shape[1]
    result=None
    for menu in x.transpose(2,0,1):
        candidate=table[menu[...,None],ids[:,None,:]]
        if result is not None:
            stay=((menu[...,None]&(1<<result))!=0)&sticky[:,None,None]
            candidate=np.where(stay,result,candidate)
        result=candidate
    return result+np.arange(0,8*len(x)*n,8).reshape(len(x),n,1)


def prepare(h,row):
    b=row['batch']
    x,y=generate(h,b)
    check(digest(x)==row['before'] and x.tobytes().hex()==row['x'] and
          y.tobytes().hex()==row['y'],'service response')
    c=np.nonzero(y[:,0]==4)[1]
    fractions=y[np.arange(20)[:,None,None],np.arange(24)[None,:,None],
                (np.arange(8)[None,None,:]+c[:,None,None])%8]/4.
    sticky=(fractions[:,2,0]==1)&(fractions[:,3,1]==1)
    check(np.array_equal((fractions[:,2]!=fractions[:,3]).any(1),sticky),'mode probe')
    rng=np.random.default_rng([33972,h,b])
    ids=rng.integers(factorial(8),size=(20,512))
    d=direct_table()
    return (outcomes(d,x[:,4:16],sticky,ids),fractions[:,4:16],
            outcomes(d,x[:,16:],sticky,ids),fractions[:,16:]),sticky


def aggregate(routes,weights):
    # Sum rank masses independently at every order. Keep rank order fixed.
    h,n,m=routes.shape
    flat=routes.reshape(-1)
    v=np.broadcast_to(weights[:,None,:],(h,n,m))
    return np.bincount(flat,v.reshape(-1),minlength=h*n*8).reshape(h,n,8)


def back(routes,residual):
    return residual.reshape(-1)[routes].sum(axis=1)


def normalized(a):
    b=np.exp(a-a.max(axis=1)[:,None])
    return b/b.sum(axis=1)[:,None]


def derivative(p,g):
    return (g-(p*g).sum(axis=1)[:,None])*p


def propagate(theta,indices,targets):
    w=theta.reshape(9,24)
    first=np.zeros((len(indices),indices.shape[2]))
    previous=np.zeros_like(targets)
    states=[]
    for k in range(1,5):
        p=normalized(first)
        now=aggregate(indices,p)
        if k==1:
            flat=now
        l=np.log((targets+.02)/(now+.02))
        z=np.empty((now.size,8))
        for col,a in enumerate((targets,now,flat,targets-now,l)):
            z[:,col]=a.ravel()
        z[:,5]=k*.25
        z[:,6]=previous.ravel()
        z[:,7]=1.
        hidden=np.tanh(z@w[:8])
        previous=(hidden@w[8]).reshape(now.shape)+l*.25
        first+=back(indices,previous)/np.sqrt(indices.shape[1])
        states.append((z,hidden,p,now))
    return normalized(first),states


def evaluate(theta,inputs,exchange):
    # Later outcomes first enter after both the posterior and forecasts.
    evidence,observed,future,truth=inputs
    posterior,trace=propagate(theta,evidence,observed)
    forecast=aggregate(future,posterior)
    goal=truth[np.arange(len(truth))-1] if exchange else truth
    diff=forecast-goal
    objective=float(np.mean(np.sum(np.square(diff),axis=-1)))
    seed=2*diff/(len(goal)*goal.shape[1])
    dlog=derivative(posterior,back(future,seed))
    dw=np.zeros((9,24))
    w=theta.reshape(9,24)
    extra=np.zeros_like(observed)
    for z,hidden,p,now in reversed(trace):
        # dlog also traverses the additive identity from the previous logits.
        message=extra+aggregate(evidence,dlog)/np.sqrt(evidence.shape[1])
        v=message.ravel()
        dw[8]+=hidden.T@v
        jac=(v[:,None]*w[8])*(1.-hidden*hidden)
        dw[:8]+=z.T@jac
        dx=jac@w[:8].T
        extra=dx[:,6].reshape(now.shape)
        estimate=(dx[:,1]-dx[:,3]).reshape(now.shape)
        estimate-=(dx[:,4].reshape(now.shape)+.25*message)/(now+.02)
        dlog+=derivative(p,back(evidence,estimate))
    return objective,dw.ravel(),forecast


def start(h):
    rng=np.random.default_rng([99320,h])
    theta=np.concatenate((.18*rng.standard_normal(192),.02*rng.standard_normal(24)))
    return np.stack((theta,theta*0.,theta*0.))


def step(state,j,g):
    w,m,v=state
    m[:]=.9*m+.1*g
    v[:]=.999*v+.001*g*g
    w[:]-=.004*(m/(1-.9**j))/(np.sqrt(v/(1-.999**j))+1.e-8)


NAMES=('real','swap')
STOPS=(0,5,50,*range(100,501,50))
HOLDS=(0,5,50,500)


def exact(t):
    return digest(t.astype('<f8'))


def finite(theta,data,exchange,seed):
    # Leave the likelihood derivative out of this check.
    loss,grad,forecast=evaluate(theta,data,exchange)
    rng=np.random.default_rng(seed)
    direction=rng.normal(size=grad.shape)
    direction/=np.linalg.norm(direction)
    u=1.e-5
    def unrolled(w):
        e,y,q,f=data
        prior,states=propagate(w,e,y)
        z=aggregate(q,prior)
        if exchange:
            f=np.concatenate((f[-1:],f[:-1]))
        return np.sum((z-f)**2)/(z.shape[0]*z.shape[1])
    estimate=(unrolled(theta+u*direction)-unrolled(theta-u*direction))/(2*u)
    return abs(float(grad@direction)-float(estimate))


def check_pricing(log):
    meters=[log['setup'],*log['costs']]
    check(len(meters)==1+len(STOPS),'meter count')
    for s in meters:
        check(set(s)=={'cpu','wall','kib'} and all(v>=0 and np.isfinite(v)
                                                    for v in s.values()),'clock')
    check(log['cost']=={k:(max if k=='kib' else sum)(a[k] for a in meters)
                        for k in ('cpu','wall','kib')},'cost sum')


def serialize(params):
    return {k:v.astype('<f8').tobytes().hex() for k,v in params.items()}


def countercheck(h,log,source):
    check(log['h']==h and log['tape']==source['sha'],'input link')
    check(len(log['updates'])==500 and set(log['validation'])==
          {str(20*j) for j in HOLDS},'exposures')
    check_pricing(log)


def train(h,source,log):
    rows=paid(source,h)
    countercheck(h,log,source)
    valid=[prepare(h,r)[0] for r in rows[500:]]
    params={k:start(h) for k in NAMES}
    parent=source['sha']
    gradient_error=[]
    same=swaps=sticky_count=0
    previous=0
    validation={}
    baseline=[evaluate(np.zeros(216),batch,False)[0] for batch in valid]
    for c,j in enumerate(STOPS):
        receipts=[]
        for b in range(previous,j):
            data,modes=prepare(h,rows[b])
            actual=log['updates'][b]
            measured=[]
            same+=int((data[3]==np.roll(data[3],1,axis=0)).all(2).sum())
            swaps+=int((modes!=np.roll(modes,1)).sum())
            sticky_count+=int(modes.sum())
            for a,k in enumerate(NAMES):
                state=params[k]
                if b in (0,499):
                    gradient_error.append(finite(state[0],data,bool(a),[550341,h,b,a]))
                loss,g,pred=evaluate(state[0],data,bool(a))
                step(state,b+1,g)
                values=[loss,float(np.linalg.norm(g)),exact(pred),exact(g),exact(state[0])]
                diff=[i for i,(x,y) in enumerate(zip(actual[a],values)) if x!=y]
                check(actual[a]==values,('update',h,b,k,diff,actual[a],values))
                measured.append(values)
            receipts.append(measured)
        scores={}
        if j in HOLDS:
            for k in NAMES:
                scores[k]=[evaluate(params[k][0],batch,False)[0] for batch in valid]
            check(scores==log['validation'][str(20*j)],('validation',h,j))
            validation[20*j]={k:sum(s)/len(s) for k,s in scores.items()}
        encoded=serialize(params)
        # Public commitments suffice for the full chain including optimizer state.
        chunk=dict(parent=parent,step=j,h=h,validation=scores,events=receipts,
                   weights=encoded,cost=log['costs'][c],seal=digest(encoded))
        if j==0:
            chunk['setup']=log['setup']
        parent=digest(chunk)
        previous=j
    check(parent==log['end'],('end',h))
    check(max(gradient_error)<1.e-8,'derivative')
    return dict(h=h,tape=source['sha'],end=parent,validation=validation,
                equal_rolled_votes=same,cross_law=swaps,sticky=sticky_count,
                max_derivative_error=max(gradient_error),log_ratio=sum(baseline)/len(baseline))


def run(path):
    rows=[]
    practice_cpu=fit_cpu=0.
    for h in range(8):
        t=time.process_time()
        source=read(path/f'practice-{h}.json.gz')
        log=read(path/f'trained-{h}.json.gz')
        result=train(h,source,log)
        rows.append(result)
        print('history',h,'CPU seconds',time.process_time()-t,file=sys.stderr,flush=True)
        practice_cpu+=source['cost']['cpu']
        fit_cpu+=log['cost']['cpu']
    return dict(groups=rows,train_installations=80000,validation_installations=800,
                purchases=80800*24,moves=80800*120,fields=80800*24*24,bins=80800*24*8,
                measured_generation_cpu=practice_cpu,measured_fit_cpu=fit_cpu,
                gradients=8000,checkpoints=8*len(STOPS),directions=32,
                validation_means={20*j:{k:sum(r['validation'][20*j][k] for r in rows)/8
                                         for k in NAMES} for j in HOLDS},
                log_ratio=sum(r['log_ratio'] for r in rows)/8)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('assortment'))
    p=parser.parse_args()
    print(json.dumps(run(p.root),sort_keys=True,separators=(',',':')))
