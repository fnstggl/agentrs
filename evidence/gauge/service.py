"""Cumulative CPU for serving the frozen proposal prior and edit selector."""
import marshal
import sys
import numpy as np
import torch
from torch.nn import functional as F
from lab.condition import execute
from .records import (FIRST, archive, read, measure, eligible, canonical, digest, require)
from .port import history
from .train import load
from .rank import load as ranking, predict
from .induce import evidence, nearest
from .edits import explore
from .preserve import emit
from .release import expand
from .solve import total
from .head import fit

METHODS=('fresh','incremental','retained','erased','memo','whole')
REQUESTS={'several':(4,8,16,32),'final':(32,)}


def from_bytes(v):
    return torch.from_numpy(np.frombuffer(v,np.float32).copy())


def running(x,y,state):
    # A window never crosses an order boundary. Anchor orientation is immutable.
    last=state.get('n',0)
    require(last<len(x),'prefix extension')
    a=torch.tensor(x[last:])
    b=torch.tensor(y[last:])
    v=(2*b.float()-1)*(1 if sum(y[1])>sum(y[0]) else -1)
    s=(a%2)*2.-1
    key=a//2
    def prev(z):
        return F.pad(z[:,:-1],(1,0))
    p=prev(v)
    h=F.pad(v[:,1:],(0,1))
    left=prev(p)
    right=F.pad(v[:,2:],(0,2))
    equal=(prev(key)//2==key//2).float()
    equal[:,0]=0
    d=equal*(prev(s)*s)
    terms=torch.stack((s*v,v,s,s*v*p,s*v*h,s*p,s*h,v*p,v*h,s*left,s*right,p*h,
        s*v*left,v*left,s*right*v,equal,d,d*v*s,d*v*p,prev((key%2).float())*s*v,
        torch.ones_like(s)),2)
    arr=from_bytes(state['sum']).view(18,21) if last else v.new_zeros(18,21)
    arr.index_add_(0,key.flatten(),terms.reshape(-1,21))
    state.update(n=len(x),sum=arr.numpy().tobytes())
    cnt=arr[:,20:]
    t=torch.arange(18)
    return torch.cat((arr[:,:20]/(cnt+1).sqrt(),cnt.log1p(),(t%2).float()[:,None],
                      (t>=16).float()[:,None]),1).view(1,9,2,23)


def exchange(net,data,state,method):
    require(net.steps==2 and method in ('retained','erased','memo'),'exchange')
    cache=state.get('cache',{})
    slots=data.view(18,23).numpy()
    keys=[(None if method=='memo' else j,row.tobytes()) for j,row in enumerate(slots)]
    missing={key:j for j,key in enumerate(keys) if key not in cache}
    if missing:
        h=F.silu(net.embed(data.view(18,23)[list(missing.values())]))
        block=torch.stack((h,net.query(h),net.key(h),net.message(h)),1)
        for key,row in zip(missing,block.numpy()):
            cache[key]=row.tobytes()
    h,q,k,v=from_bytes(b''.join(cache[key] for key in keys)).view(18,4,net.width).unbind(1)
    if method=='retained':
        state['cache']={key:cache[key] for key in keys}
    if method=='memo':
        state['cache']=cache
    for stage in range(2):
        if stage:
            q,k,v=net.query(h),net.key(h),net.message(h)
        prob=(q@k.T/net.width**.5).softmax(-1)
        joined=torch.cat((h.reshape(9,2,-1).flip(1).reshape_as(h),prob@v),-1)
        h=net.mix(joined,h)
    return 32*torch.tanh(net.out(h).view(1,9,2,3)/2),18-len(missing)


def load_pair(group):
    return load(group,'live',10000),ranking(group,'both')


@torch.no_grad()
def answer(x,y,models,method,saved):
    # Only deserialize private, in-process state produced in this stream.
    state=marshal.loads(saved) if saved else {}
    history(x,y,len(x))
    key=canonical([x,y])
    if method=='whole' and key in state:
        return state[key],saved
    (net,_),sel=models
    if method in ('fresh','whole'):
        data=evidence(torch.tensor([x]),torch.tensor([y]))
    else:
        data=running(x,y,state)
    if method in ('retained','erased','memo'):
        c,skipped=exchange(net,data,state,method)
    else:
        c,skipped=net(data),0
    w=nearest(c).int().reshape(18,3).tolist()
    bank,mask,desc,*_=explore([w],[x],[y])
    values=predict(desc,sel)[0]
    ids=np.flatnonzero(mask[0])
    j=int(ids[values[ids].argmax()])
    a=emit(bank[0,j].astype(int).tolist())
    raw=expand(a['raw'])
    head=fit(execute(raw,x),y)['head']
    delivery=canonical([raw,head])
    out=dict(program=a,head=head,edit=j,bytes=len(delivery),delivery=digest(delivery),
             skipped=skipped,nominated=len(ids),prefix=digest(key),features=digest(data.numpy().tobytes()),
             scores=digest(values.tobytes()),continuous=c.flatten().tolist())
    if method=='whole':
        state[key]=out
    return out,marshal.dumps(state) if state else b''


def stream(t,group,method,deadlines):
    models,setup=measure(load_pair,group)
    saved=b''
    bill=setup
    rows={}
    valid=eligible(setup)
    for n in deadlines:
        (out,saved),fee=measure(answer,t['x'][:n],t['y'][:n],models,method,saved)
        bill=total(bill,fee)
        valid=valid and eligible(bill) and len(saved)<=2**20
        rows[str(n)]=dict(out,cost=fee,cumulative=bill,storage=len(saved),
                          ok=valid and eligible(t['cost'],10))
    return dict(load=setup,priors=[models[0][1],models[1][3]],rows=rows)


def unit(t):
    group=t['g']-FIRST
    runs={}
    for name,deadlines in REQUESTS.items():
        start=(group+3*(name=='final'))%len(METHODS)
        order=METHODS[start:]+METHODS[:start]
        runs[name]=dict(order=order,runs={m:stream(t,group,m,deadlines) for m in order})
    return dict(g=t['g'],k=t['k'],sha=t['sha'],runs=runs)


if __name__=='__main__':
    for b in sys.argv[1:]:
        require(b in ('info','horizon'),'workload')
        tapes=read('tapes-'+b)
        archive('service-'+b,lambda g,k:unit(tapes[g,k]))
