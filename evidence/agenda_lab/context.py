"""Backward search with a learned priority over unresolved contexts.
A context is a tuple of (operation, fixed input index), outermost first."""
from completion import *
from practice import train

def tables():
    i=np.arange(256,dtype=np.int16)
    a,b=i[:,None],i[None,:]
    return np.array([calc(k,a,b) for k in OPS]+[calc(4,b,a)],np.uint8)
MAP=tables()

def fill(path,p):
    for k,j in reversed(path):p=combine(k,j,p)
    return p

def invert(D,x,k,j):
    return np.take_along_axis(D,MAP[k,x[:,j]],axis=1)

def proposals(D,x):
    # All single-port attachments. Reject any impossible observation.
    n=len(x)
    q=np.take_along_axis(D[None,None,:,:],MAP[:,x.T],axis=3).reshape(56,n,256)
    count=q.sum(2)
    ids=np.flatnonzero(count.min(1))
    if not len(ids):return ids,None,None
    q=q[ids]
    count=count[ids]
    low=q.argmax(2)
    high=255-q[:,:,::-1].argmax(2)
    m=lambda z:z.mean(1)
    s=lambda z:z.std(1)
    amount=np.log2(count)
    incoming=np.log2(D.sum(1)).mean()
    center=(low+high)/510
    a=x.T[ids%8]/255
    dist=(high-low+1-count)/255
    F=[m(amount),s(amount),m(amount)-incoming,m(count==1),m(count==256),m(count<=4),
        m(q[:,:,0]),m(q[:,:,-1]),m(center),s(center),m((center-.5)**2),
        m(abs(center-a)),m((center-m(center)[:,None])*(a-m(a)[:,None])),
        m(dist),m(dist>0),m((center<.5)==(a<.5)),m(abs(a-.5)),
        m(low==0),m(high==255),m((a==0)|(a==1))]
    return ids,q,np.column_stack([*F,np.eye(7)[ids//8]]).astype('f')

def learn(seed=81530,howmany=1800):
    """Generate supervised inverse problems without using full target
    programs. The unobserved operand is a separate numeric signal."""
    r=np.random.default_rng(seed)
    samples=[]
    checked=0
    for _ in range(howmany):
        n=int(r.choice([8,12,16,32]))
        x=r.integers(0,256,(n,8),dtype=np.int16)
        # Mixture of latent distributions. No dependence on a named port.
        alpha,beta=r.uniform(.6,3,2)
        hidden=np.minimum(255,(256*r.beta(alpha,beta,n)).astype(int))
        k,j=int(r.integers(7)),int(r.integers(8))
        u=MAP[k,x[:,j],hidden]
        c=r.integers(0,256,n,dtype=np.int16)
        # Occasionally measured through an additional nonlinear transformation.
        if r.random()<.5:
            opaque=MAP[r.integers(7),c]
            D=opaque==opaque[np.arange(n),u,None]
        else:D=np.arange(256)==u[:,None]
        ids,q,F=proposals(D,x)
        assert q[ids==8*k+j][0,np.arange(n),hidden].all()
        checked+=n
        # Non-viable alternatives need no neural score. Among viable
        # alternatives learn to rank the correct proposed binding.
        if len(ids)>1:samples.append((F,(ids==8*k+j).astype('f')))
    x,y=map(np.concatenate,zip(*samples))
    params=train(x,y,seed)
    return dict(params=[v.tolist() for v in params],samples=len(samples),observations=checked,labels=len(x))

def solve(x,y,model,rule,width=12,depth=5,old=(),seed=0):
    """Backward search stops by depth. Score every reachable leaf of size
    <=2 in one sweep. Keep competition among distinct residual classes."""
    t=process_time()
    x=np.array(x,np.int16)
    y=np.array(y,np.int16)
    assert not x[0].any()
    y=y-y[0]
    assert y.min()>=0 and y.max()<=255
    D=np.arange(256)==y[:,None]
    terminals=flat(x,T)
    rng=np.random.default_rng(seed)
    seen=set()
    costs=Counter(atoms=(len(T)-8)*len(y))
    found={}
    frontier=[(0.,(),D)]
    next_memory=[]
    for step in range(depth+1):
        candidates=[]
        for score,path,dom in frontier:
            costs['visited']+=1
            good=np.arange(len(T))
            for j in np.argsort(dom.sum(1)):
                costs['leaf_checks']+=len(good)
                good=good[dom[j,terminals[good,j]]]
                if not len(good):break
            costs['exact_leaves']+=len(good)
            for b in good[:16]:
                p=fill(path,T[b])
                found[p]=max(found.get(p,-1.e20),score)
            if step==depth:continue
            ids,q,F=proposals(dom,x)
            costs['attempted']+=56
            costs['invalid']+=56-len(ids)
            if not len(ids):continue
            if rule=='learn':
                mu,sig,a,b,c,d=model
                logits=((np.tanh((F-mu)/sig@a+b)@c+d)*6).ravel()
            elif rule=='mass':logits=F[:,0]*len(x)*np.log(2.)
            elif rule=='random':logits=rng.gumbel(size=len(ids))
            else:raise ValueError(rule)
            logits-=np.logaddexp.reduce(logits)
            for idx,state,z in zip(ids,q,logits):
                child=path+(divmod(int(idx),8),)
                candidates.append((float(score+z),child,state))
        if not candidates:break
        candidates.sort(key=lambda a:(-a[0],a[1]))
        # Any reused path must still satisfy every new observation.
        # Reserve at most a quarter of the frontier for previous work.
        carried=[z for z in candidates if z[1] in old][:width//4]
        costs['reused']+=len(carried)
        frontier=[]
        for z in carried+candidates:
            key=np.packbits(z[2]).tobytes()
            if key in seen:
                costs['dedup']+=1
                continue
            seen.add(key)
            frontier.append(z)
            next_memory.append(z[1])
            if len(frontier)>=width:break
        if not frontier:break
    order=sorted(found,key=lambda p:(cost(p),-found[p],str(p)))
    if not order:
        # A consistent solution is not guaranteed. No silent drop.
        order=[int(np.abs(x-y[:,None]).mean(0).argmin())]
        costs['fallback']+=1
    return order,next_memory,dict(costs),process_time()-t

if __name__=='__main__':
    t=process_time()
    result=learn()
    with open('binding.json','x') as f:print(json.dumps(result,separators=(',',':')),file=f)
    print(result['samples'],result['observations'],result['labels'],process_time()-t)
