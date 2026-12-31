"""Operational reuse with exact cold, cached and sufficient-statistics controls."""
import numpy as np
import ctypes as ct
from . import grade,host,learn,port,proposal as p
from .compile import emit
from .records import (CACHE,read,measure,digest,canonical,archive,total,require,eligible,FIRST)
from .review.rival import _law

TIMES=(16,20,24,32)
METHODS=('fresh','cache','increment','erase','warm')


def compile_table():
    f=ct.CDLL(str(CACHE/'fast.so')).prepare
    f.argtypes=[ct.c_void_p]*2
    f.restype=None
    r=np.empty((40320,8),'u1')
    t=np.zeros((256,len(r)),'u1')
    f(r.ctypes.data,t.ctypes.data)
    return r,t


def roll(theta,i,y,first,old,skip):
    # Preserve the uniform baseline as a feature on every call.
    a=theta[:8*learn.D].reshape(8,learn.D)
    v=theta[8*learn.D:]
    logits=np.zeros((1,40320))
    if old is not None:
        q=np.log(old)
        logits=.5*(q-q.mean())
    msg=np.zeros_like(y)
    for j in range(skip,4):
        z=first if not j else learn.votes(i,learn.normalize(logits))
        ratio=np.log((y+.02)/(z+.02))
        f=np.stack((y,z,first,y-z,ratio,np.full_like(z,(j+1)/4),msg,np.ones_like(y)),axis=3)
        u=np.tanh(f.reshape(-1,8)@a)
        msg=.25*ratio+(u@v).reshape(z.shape)
        logits+=learn.gather(i,msg)/np.sqrt(i.shape[1])
    return learn.normalize(logits)[0]


def store(state):
    if not state:
        return ()
    return tuple(a.tobytes()for a in state)


def response(x,k,top):
    x=np.array(x,'u1')
    if not k:
        return top[x[:,-1]]
    a=top[x[:,0]]
    for m in (x[:,1,None],x[:,2,None]):
        a=np.where(m>>a&1,a,top[m[:,0]])
    return a


def call(x,y,h,method,cache,tables):
    port.check(x,y)
    ranks,top=tables
    v=np.roll(y,-y[0].index(6),axis=1)
    k=_law(x,v.tolist())
    n=len(x)
    inc=method in ('warm','erase','increment')
    old=None
    if cache:
        before=np.frombuffer(cache[0],'u1').reshape(-1,len(ranks))
        j=len(before)
        new=response(x[j:],k,top)
        t=np.concatenate([before,new])
    else:
        j=0
        new=t=response(x,k,top)
    if cache and inc:
        b=np.frombuffer(cache[1],'?').copy()
        b&=np.all(v[j:][np.arange(n-j)[:,None],new]!=0,axis=0)
        prior=np.frombuffer(cache[2],'<f8').reshape(-1,8)
        if method=='warm' and len(cache)==4:
            old=np.frombuffer(cache[3],'<f8')[None]
    else:
        b=np.all(v[np.arange(n)[:,None],t]!=0,axis=0)
        prior=np.empty((0,8))
    require(b.any(),'no ranks')
    extra=[]
    log=dict(start=j,mapped=n-j,support=int(b.sum()),fitted=n)
    common=not k and bool((v.max(1)==6).all())
    if common:
        idx=int(np.flatnonzero(b)[0])
        spec=[0,[ranks[idx].tolist()for _ in range(6)]]
        first=np.empty((0,8))
    else:
        # If the direct branch was used before, no previous moments are present.
        i=learn.index(t[None,2:])
        r=len(prior)
        require(r==0 or r==j-2,'earlier responses')
        more=learn.votes(learn.index(t[None,r+2:]),np.full((1,len(ranks)),1/len(ranks)))
        first=np.concatenate([prior,more[0]],axis=0)
        omit=2 if cache and method in ('warm','erase') else 0
        post=roll(p.weights(h,'learned'),i,v[None,2:]/6,first[None],old,omit)
        log.update(steps=4-omit,saved_rows=r,carried=old is not None,mass=digest(post.tobytes()))
        if method=='warm':
            extra.append(post)
        z=post*b
        z/=z.sum()
        menu,sample,stream=p.draw(z,n)
        bank,hits,record=p.propose(t,v,menu)
        goal=p.scenarios()
        q=p.forecasts(top,goal,k,sample)
        target=6*np.stack([np.bincount(row,minlength=8)for row in q])
        win,loss=p.select(bank,hits,target,goal,k,top)
        log.update(quantiles=stream,proposals=digest(canonical(record)),choice=win,
                   bank=digest(bank.astype('<u2').tobytes()),selection=loss)
        spec=[k,ranks[bank[win]].tolist()]
    out=()
    if inc:
        out=store((t,b,first,*extra))
    if method=='cache':
        out=cache or store((t,))
    return emit(spec),log,out


def unit(t,a):
    h=t['g']-FIRST
    require(t['sha']==a['sha'],'acquisition')
    goal=host.goals(t['g'],t['k'])
    tables,start=measure(compile_table)
    retained={m:()for m in METHODS}
    costs={m:start for m in METHODS}
    history={}
    for step,n in enumerate(TIMES):
        x,y=t['x'][:n],t['y'][:n]
        row={}
        order=(h+step)%len(METHODS)
        for m in METHODS[order:]+METHODS[:order]:
            (v,log,cache),fee=measure(call,x,y,h,m,retained[m],tables)
            retained[m]=cache
            grade_cost=total(start,fee) if n==16 else fee
            z=grade.one(t,dict(v,cost=grade_cost),n,goal)
            paid=total(fee,z['fee'])
            costs[m]=total(costs[m],paid)
            ok=z['ok'] and eligible(costs[m],20)
            z.update(ok=ok,q=z['q'] if ok else 0.)
            row[m]=dict(log=log,spec=v['spec'],size=sum(map(len,cache)),state=[digest(v) for v in cache],
                        work=fee,cost=paid,cumulative=costs[m],result=z)
        require(len({row[m]['result']['artifact'] for m in (METHODS if step==0 else METHODS[:3])})==1,
                'exact implementations')
        if n in (16,32):
            f=a['arms']['learned' if n==16 else 'learned-cold']
            require(row['fresh']['result']['artifact']==f['sha'],'original endpoint')
        history[n]=row
    return dict(g=t['g'],k=t['k'],sha=t['sha'],steps=history,init=start,
                table_bytes=sum(a.nbytes for a in tables),buyer=t['cost'],
                final=total(start,history[32]['fresh']['cost']))


if __name__=='__main__':
    t=read('buy-pairs')
    a=read('proposal-pairs')
    archive('service',lambda g,k:unit(t[g,k],a[g,k]))
