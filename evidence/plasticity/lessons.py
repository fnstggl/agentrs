"""On-policy practice with unrelated random programs. No system models here."""
from circuit import *
def sample(rng):
    a=[]
    for j in range(N):
        a.append(int(rng.integers(5)))
        for _ in range(2):
            if rng.random()<.32:a.append(int(rng.choice([L]+list(range(K+L,L*2)))))
            elif rng.random()<.26:a.append(0)
            else:a.append(int(rng.integers(K+j)))
    return np.array(a,np.int32)

def problem(seed):
    rng=np.random.default_rng(seed)
    x=rng.integers(0,9,size=(96,14),dtype=np.int32)
    x[:8]=0
    # Construct a contingent task: commissioning matches the passthrough,
    # current-input lookup cannot predict all subsequent readings.
    for k in range(5000):
        g=sample(rng)
        y=run(g,x)
        if (y[0]!=0).any() or np.unique(y).size<4:continue
        hits=np.bincount((x[8:]*9+y[8:]).ravel(),minlength=81).reshape(9,9).max(1).sum()
        if hits<.75*x[8:].size:
            return x,y,g,k+1
    raise RuntimeError('insufficient diversity')

def schedule(x,y,seed,weights,n=16,policy='online',budget=512):
    if policy=='online':sizes=[8,10,12,14,16]
    elif policy=='early':sizes=[8,16]
    elif policy=='reverse':sizes=[8,10,12,14,16]
    else:sizes=[n]
    order=list(range(n))
    if policy=='reverse':order[8:]=order[8:][::-1]
    total=budget*60
    spent=0
    graphs=None
    log=[]
    for j,k in enumerate(sizes):
        ids=order[:k]
        trials=budget if policy in ('online','reverse') else (total//24 if policy=='early' else (budget*5 if policy=='wide' else total//k))
        graphs,meta,bill=evolve(graphs,x[ids],y[ids],trials,seed+31*j,weights)
        spent+=trials*k
        log.append([k,graphs[0].tolist(),meta[0].tolist(),bill.tolist()])
    return graphs[0],log,spent*x.shape[1]

def reward(x,y,seed,w,budget=128):
    g,_,_=schedule(x,y,seed,w,budget=budget)
    v=evaluate(g,x[:16],y[:16],x[32:])
    return (v==y[32:]).mean()

def optimize(seed,steps,practice,budget):
    rng=np.random.default_rng(seed)
    a=np.zeros((4,5))
    def dist(z):
        v=np.exp(z-z.max(1,keepdims=True))
        return .075+.625*v/v.sum(1,keepdims=True)
    log=[]
    for i in range(steps):
        summed=0
        for j in range(practice):
            key=int(rng.integers(1<<29))
            x,y,g,draws=problem(key)
            eps=rng.normal(size=a.shape)
            plus=reward(x,y,key,dist(a+.65*eps),budget)
            minus=reward(x,y,key,dist(a-.65*eps),budget)
            summed=summed+(plus-minus)*eps
            log.append([key,draws,plus,minus])
        a+=6*summed/practice
        a=np.clip(a,-3,3)
    return dist(a),log
