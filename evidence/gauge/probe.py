"""Score alternative purchases by their effect on the selected, freshly calibrated program."""
from io import BytesIO
import json,sys
import torch
import numpy as np
from .buyer import patterns,inflate
from .port import OPEN,price
from .practice import BATCH,replies
from .rank import load as load_rank,predict as score
from .train import load
from .induce import evidence,nearest
from .edits import explore,forecast,predict
from .records import CACHE,digest,canonical,commit_once,require,pack,path,measure

ROOT=CACHE/'inquiry'
TEMPLATES=np.array([[inflate(t,j) for t in patterns()] for j in range(8)],np.int16)
BLIND=16


def practice(group,i):
    g=1900+group
    n=(6,10,14,18)[i%4]
    rng=np.random.default_rng([2518060,g,i])
    x=rng.integers(36,size=(BATCH,32,8),dtype=np.int16)
    x[:,:2]=OPEN
    for j in range(2,n):
        ptr=10 if j<6 else rng.integers(16,size=BATCH)
        x[:,j]=TEMPLATES[(j-2)%8,ptr]
    offers=rng.random((BATCH,16)).argsort(1)[:,:4]
    x[:,n:n+4]=TEMPLATES[(n-2)%8,offers]
    for j in range(2):
        x[:,n+4+j]=TEMPLATES[(n-1+j)%8,rng.integers(16,size=BATCH)]
    inside=x.copy()
    inside[::5]=32+x[::5]%4
    y=replies(inside,g,i)
    return n,x,y,offers


def learners(g):
    (net,h)=load(g,'live',10000)
    sel=load_rank(g,'both')
    return net,h,sel


def construct(models,x,y):
    net,_,sel=models
    with torch.no_grad():
        v=net(evidence(torch.as_tensor(x).long(),torch.as_tensor(y)))
    weights=nearest(v).numpy().astype(np.int16)
    bank,mask,features,head,ll,terms,z=explore(weights,x,y)
    scores=score(features,sel)
    chosen=np.where(mask,scores,-np.inf).argmax(1)
    return bank,mask,head,scores,chosen


def estimate(info,offers):
    bank,mask,head,scores,chosen=info
    state=forecast(bank,offers)
    p=predict(head,state)
    q=p[np.arange(len(offers)),chosen]
    return state,p,q


def describe(x,y,offers,info):
    bank,mask,head,scores,chosen=info
    state,p,live=estimate(info,offers)
    n=x.shape[1]
    s=(offers%2)*2.-1
    f=(offers%4>=2)
    anchor=offers//4==8
    slot=(n-2)%8
    use=x//4==slot
    changed=(x%4>=2)
    bit=x%2
    count=use.sum((1,2))
    same=s[:,:,1:]==s[:,:,:-1]
    def avg(v):
        return v.mean(-1)
    # Prefix-only features for the no-feedback exposure policy.
    ones=np.ones(s.shape[:2])
    def prev(v):
        return ones*np.asarray(v)[:,None]
    def reduce(v):
        return v.mean((1,2))
    design=[ones*n/32,prev(count/32),prev(reduce(use&changed)),prev(reduce(use&(bit==1))),
        avg(s),avg(f),avg(anchor),avg(s*f),avg(s*anchor),avg(same),avg(f[:,:,1:]!=f[:,:,:-1]),
        avg(f[:,:,1:]&same),s[:,:,0],s[:,:,-1],f[:,:,0],f[:,:,-1]]
    require(len(design)==BLIND,'blind width')
    prior=mask/mask.sum(1,keepdims=True)
    def mixture(a):
        return (a*prior[...,None,None]).sum(1)
    mean=mixture(p)
    var=mixture((p-mean[:,None])**2)
    w=np.exp(scores-scores.max(1,keepdims=True))*mask
    w=w/w.sum(1,keepdims=True)
    soft=(w[...,None,None]*p).sum(1)
    signs=(2*bit.astype(np.int16)-1)*(2*y-1)
    def local(v):
        return prev((v*use).sum((1,2))/(count+1))
    current=head[np.arange(len(head)),chosen]
    inputs=design+[avg(var),var.max(2),avg(var*f),avg(var*anchor),avg(abs(live-mean)),
        avg(abs(soft-mean)),avg(abs(soft-live)),avg(live),avg(abs(live-.5)),
        avg(abs(live[:,:,1:]-live[:,:,:-1])),avg((live-.5)*s),avg(abs(mean-.5)),
        avg((mean-.5)*s),avg(abs(mean-.5)*f),prev(scores.max(1)),prev(scores.std(1)),
        prev(current[:,0]),prev(abs(current[:,1])),local(signs),local(signs*changed),
        local(signs*(~changed)),local(y),prev(reduce(y)),prev(mask.mean(1))]
    data=np.stack(inputs,-1).astype(np.float32)
    require(np.isfinite(data).all(),'features')
    return data,live,avg(var)


def held_loss(info,x,y):
    _,_,p=estimate(info,x)
    return np.square(p-y).mean((1,2))


def intervention(models,data):
    n,x,y,choices=data
    base=construct(models,x[:,:n],y[:,:n])
    features,pred,variance=describe(x[:,:n],y[:,:n],x[:,n:n+4],base)
    goal=x[:,24:],y[:,24:]
    start=held_loss(base,*goal)
    changes=[]
    values=[]
    for i in range(4):
        losses=[]
        edits=[]
        for extra in (0,2):
            use=[*range(n),n+i,*range(n+4,n+4+extra)]
            new=construct(models,x[:,use],y[:,use])
            losses.append(held_loss(new,*goal))
            edits.append(new[-1])
        values.append(np.stack(losses,1))
        changes.append(np.stack(edits,1))
    error=np.stack(values,1)
    return dict(x=x,y=y,choices=choices,features=features,pred=pred,variance=variance,
         root=base[-1],edits=np.stack(changes,1),start=start,error=error,
         value=start[:,None,None]-error-np.array([.001,.003]))


def group_run(g):
    models,fee=measure(learners,g)
    root=ROOT/str(g)
    root.mkdir(exist_ok=True,parents=True)
    for i in range(12):
        f=root/f'{i}.npz'
        if not f.exists():
            data,buy=measure(practice,g,i)
            arrays,c=measure(intervention,models,data)
            info=dict(group=g,block=i,n=data[0],emitter=models[1],ranker=models[2][3],
                   setup=fee,buy=buy,fit=c,charge={k:BATCH*v for k,v in price(32).items()},
                   seals={k:digest(v.tobytes()) for k,v in arrays.items()})
            buf=BytesIO()
            np.savez(buf,info=np.frombuffer(canonical(info),np.uint8),**arrays)
            commit_once(f,buf.getvalue())
        if i in (0,5,11):
            print(g,i,flush=True)


def block(g,i):
    with np.load(ROOT/str(g)/f'{i}.npz',allow_pickle=False) as f:
        t=json.loads(f['info'].tobytes())
        data={k:f[k] for k in t['seals']}
    require((t['group'],t['block'])==(g,i) and all(digest(z.tobytes())==t['seals'][k]
                 for k,z in data.items()),'practice history')
    return t,data


def collect():
    rows=[]
    for g in range(8):
        out=[]
        for i in range(12):
            t,d=block(g,i)
            out.append(dict(t,**{k:d[k].tolist() for k in ('choices','root','edits','start','error','value')}))
        rows.append(out)
    commit_once(path('probe'),pack(rows))


if __name__=='__main__':
    if len(sys.argv)==1:
        collect()
    else:
        for g in map(int,sys.argv[1:]):
            group_run(g)
