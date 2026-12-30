"""Use a retained context both for querying and for completing a graph."""
from context import *
from collections import defaultdict

def search(tape,w,method,width,old=()):
    x,y=map(lambda z:np.array(z,np.int16),zip(*tape))
    assert not x[0].any()
    base=solve(x,y,w,method,width,depth=4,old=old)
    bank,retained,counts,cpu=base
    t=process_time()
    terms=flat(x,T)
    # One terminal check at a time. Commit nothing from a projected
    # response until the same syntax has survived *all* observations.
    found={} if counts.get('fallback') else {p:0. for p in bank}
    done=set()
    visits=Counter()
    short=sorted(retained,key=len)
    alive=[]
    for path in short:
        if len(path)!=4:continue
        dom=np.arange(256)==(y-y[0])[:,None]
        for k,j in path:dom=invert(dom,x,k,j)
        ids,Q,F=proposals(dom,x)
        visits['proposed']+=56
        visits['invalid']+=56-len(ids)
        if not len(ids):continue
        if method=='learn':
            mu,sig,a,b,c,d=w
            logits=((np.tanh((F-mu)/sig@a+b)@c+d)*6).ravel()
        elif method=='mass':logits=F[:,0]*len(x)*np.log(2.)
        else:raise ValueError(method)
        logits-=np.logaddexp.reduce(logits)
        for idx,state,z in zip(ids,Q,logits):
            child=path+(divmod(int(idx),8),)
            # No pruning on rank here. Find all constraints that can
            # really be completed. Record equivalent sets separately.
            key=np.packbits(state).tobytes()
            if key in done:
                visits['equivalent']+=1
                continue
            done.add(key)
            good=np.arange(len(T))
            for i in np.argsort(state.sum(1)):
                visits['checks']+=len(good)
                good=good[state[i,terms[good,i]]]
                if not len(good):break
            if not len(good):continue
            alive.append(child)
            visits['compatible']+=len(good)
            # Truncate only after checking every possible two-gate child.
            for j in good[:16]:
                p=fill(child,T[j])
                found[p]=max(found.get(p,-1.e20),float(z))
    solutions=sorted(found,key=lambda p:(cost(p),-found[p],str(p)))
    if solutions:assert np.array_equal(run(solutions[0],x),y-y[0])
    return dict(chosen=solutions[0] if solutions else bank[0],solutions=solutions[:24],
        total=len(solutions),retained=retained,supported=alive,
        first=counts,last=dict(visits),cpu=cpu+process_time()-t)

def experiment(state,key,blind=False):
    # A partial context may imply many values. Predict the entire
    # conditional histogram induced by a uniform unfilled 8-bit operand.
    # Scores are expected fractions of *other* hypotheses disproved.
    t=process_time()
    r=np.random.default_rng(key)
    X=r.integers(0,256,(128,8),dtype=np.int16)
    X[64:]=r.choice(np.array([0,1,127,128,254,255],np.int16),(64,8))
    n=len(X)
    def forecast(p):
        v=np.broadcast_to(np.arange(256),(n,256))
        for k,j in reversed(p):v=MAP[k,X[:,j,None],v]
        return v
    parts=[p for p in state['retained'] if len(p) in (2,3,4)]
    full=state['solutions']
    H=[forecast(p) for p in parts]
    H+=[np.broadcast_to(run(p,X)[:,None],(n,256)) for p in full]
    if not H or blind:return dict(indices=[0,1,2,3],x=X[:4].tolist(),cpu=process_time()-t)
    H=np.array(H)
    bins=np.zeros(H.shape,np.uint16)
    np.add.at(bins,(np.arange(len(H))[:,None,None],np.arange(n)[None,:,None],H),1)
    support=bins!=0
    q=bins.astype(np.float32)/256.
    # Probability that h' would be eliminated when the h model is right.
    eliminate=1-np.einsum('hiv,kiv->ihk',q,support,optimize=True)
    weight=np.ones(len(H))
    if full and parts:weight[len(parts):]=len(parts)/len(full)
    weight/=weight.sum()
    rem=weight[:,None]*weight[None,:]
    chosen=[]
    values=[]
    for _ in range(4):
        scores=(eliminate*rem).sum((1,2))
        scores[chosen]=-1.
        i=int(scores.argmax())
        chosen.append(i)
        values.append(float(scores[i]))
        rem*=1-eliminate[i]
    # Compressed forecasts for the chosen interventions.
    masks=[]
    for matrix in bins[:,chosen]:
        masks.append([np.packbits(m>0).tobytes().hex() for m in matrix])
    return dict(indices=chosen,x=X[chosen].tolist(),values=values,partials=parts,support=masks,cpu=process_time()-t)
