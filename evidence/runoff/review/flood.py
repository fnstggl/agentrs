"""Conventional repeated-flood protocol with conditional particle estimation."""
from collections import Counter
from functools import lru_cache
from itertools import permutations,combinations,product
from random import Random
import numpy as np

SIGMA2 = 1.25**2
GRID = .85+.30*(np.arange(48)+.5)/48
N = 1536
PANEL = 384
assert N%PANEL==0
OPEN = [[4],[22]]
SOLO = [[18*i+17]*6 for i in range(8)]
CHEAP = [18*i+16 for i in range(6)]
SPECIAL = 2*8*8*25
STRUCT = ('Direct','Transit')


def encode(law,i,j):
    return (law*8+i)*8+j


def decode(edge):
    number,cap = divmod(int(edge),25)
    u,j = divmod(number,8)
    return u//8,u%8,j,2+cap//5,2+cap%5


def unpack(edges):
    c,p = [0]*8,[]
    for e in edges:
        law,i,j,a,b = decode(e)
        c[i],c[j]=a,b
        p.append([i,j])
    return [STRUCT[law],c,sorted(p)]


def synthetic(seed,count):
    """Unlabelled auxiliaries under the public goal distribution."""
    rng = Random(seed)
    lines = []
    for q in range(count):
        w=[]
        for _ in range(rng.randint(9,14)):
            i = w[-1]//18 if q>=count//2 and w and rng.random()<.5 else rng.randrange(8)
            w.append(18*i+2*rng.randrange(9)+rng.randrange(2))
        lines.append(w)
    return lines


def designs():
    pool = []
    def offer(xs,d=1,v=8):
        pool.append([18*i+2*v+d for i in xs])
    for i,j in permutations(range(8),2):
        offer([i,j]*3)
        offer([i,j]*2+[i])
        offer([i,i,j,j],0,6)
    for i,j,k in permutations(range(8),3):
        offer([i,j,k]*2)
        if i<j:
            offer([i,j,k]*2,0,6)
    for w in combinations(range(8),4):
        offer(w,0,6)
        offer(w[::-1],0,8)
    for w in combinations(range(8),6):
        offer(w,0)
        offer(w[::-1],1)
    for i in range(8):
        offer([i]*6,0)
        offer([i],0,6)
        offer([i,i],0,6)
        offer([i]*6,1)
    # Saturated and low-volume contrasts for three and four occupied sites.
    for n in (2,3):
        for w in combinations(range(8),n):
            offer(w,0,6)
            offer(w,0,8)
    return list(dict.fromkeys(tuple(x) for x in pool))


def table(words):
    """Map an edge and its capacities to a vector of cumulative readings."""
    h = max(map(len,words))
    batch = len(words)
    line = np.zeros((h,batch),dtype=np.int16)
    valid = np.zeros((h,batch),dtype=bool)
    for q,w in enumerate(words):
        line[:len(w),q] = w
        valid[:len(w),q] = True
    result = np.zeros((SPECIAL,batch),np.int8)
    for i in range(8):
        for j in range(8):
            if i==j:
                continue
            d = (line%2).astype(np.int8)
            v = ((line%18)//2).astype(np.int8)
            src = v*(line//18==i)
            dst = v*(line//18==j)
            a = np.arange(2,7,dtype=np.int8)[:,None]
            b = a[:,None,:]
            filled = np.zeros((5,batch),np.int8)
            stream = []
            for t in range(h):
                value = np.maximum(0,filled-d[t])+src[t]
                filled = np.minimum(value,a)
                stream.append(value-filled)
            for law in range(2):
                level = np.zeros((5,5,batch),np.int8)
                collected = np.zeros_like(level)
                for t in range(h):
                    spill = stream[t-law] if t>=law else 0
                    z = np.maximum(0,level-d[t])+dst[t]+spill
                    level = np.minimum(z,b)
                    collected += (z-level)*valid[t]
                offset = 25*encode(law,i,j)
                result[offset:offset+25] = collected.transpose(1,0,2).reshape(25,batch)
    return result


@lru_cache(maxsize=1)
def library():
    edges=[]
    for law in range(2):
        for source in combinations(range(8),4):
            for sinks in permutations(sorted(set(range(8))-set(source))):
                edges.append([encode(law,i,j) for i,j in zip(source,sinks)])
    words = [list(w) for w in designs()]
    refs = synthetic(299401,192)
    return np.array(edges),words,table(words),table(refs)


def counts(tab,edge):
    # At most 14 ticks of 8 total each, so every aggregate fits in int8.
    return tab[edge[:,0]]+tab[edge[:,1]]+tab[edge[:,2]]+tab[edge[:,3]]


def sample(pdf,rng,size=None):
    cdf = np.cumsum(pdf,axis=-1)
    if size is not None:
        quantile = (np.arange(size)+rng.random())/size*cdf[-1]
        result = np.searchsorted(cdf,quantile)
        rng.shuffle(result)
        return result
    return (cdf<rng.random(cdf.shape[:-1])[...,None]*cdf[...,-1:]).sum(axis=-1)


def init(y,top):
    """Sum out the two capacities at each edge for every ordering and gain."""
    # y includes the two nonzero cost opening purchases.
    u = np.arange(128)
    i,j,law = (u//8)%8,u%8,u//64
    a,b = np.arange(25)//5+2,np.arange(25)%5+2
    src = (38-6*law[:,None]-a-b)[:,None,:]
    dst = 43-b
    gain = GRID[None,:,None]
    loss = (src*gain-y[2+i,None,None])**2+(dst*gain-y[2+j,None,None])**2
    weights = np.exp(-loss/(2*SIGMA2))
    edge = np.log(np.maximum(1e-300,weights.mean(axis=2)))
    logp = edge[top].sum(axis=1)-np.log(len(top))
    # Controls have no free capacity draws. Sign is fixed from the eight large readings.
    control = np.array([sum((t-GRID*m)**2 for t,m in zip(y,row)) for row in ([2,2]+[48]*8,[0,0]+[39]*8)])
    control = -(control-(y[:2]**2).sum())/(2*SIGMA2)
    control[1] -= np.log(2.)  # Keep or Flip has one compatible orientation.
    raw = np.r_[logp.ravel(),control.ravel()]
    post = np.exp(raw-raw.max())
    prob = post[-control.size:].sum()/post.sum()
    return np.exp(logp-logp.max()),weights,float(prob)


def update(tab,y,edges):
    values = counts(tab,edges).astype(float)
    xy = values@y
    xx = np.sum(values*values,axis=1)
    score = (xy[:,None]*GRID-.5*xx[:,None]*GRID**2)/SIGMA2
    peak = score.max(axis=1)
    density = np.exp(score-peak[:,None])
    return density,peak+np.log(density.sum(axis=1))


def refresh(tab,y,edges,g,rng):
    n=len(edges)
    data = tab.astype(float)
    five = data.reshape(-1,25,len(y))
    norms = (five*five).sum(axis=-1)
    total = counts(data,edges)
    for k in rng.permutation(4):
        right = edges[:,k]//25
        total -= data[edges[:,k]]
        remain = y-g[:,None]*total
        score = (np.einsum('nji,ni->nj',five[right],remain)-.5*g[:,None]*norms[right])*g[:,None]/SIGMA2
        draw = sample(np.exp(score-score.max(axis=1)[:,None]),rng)
        edges[:,k] = right*25+draw
        total += data[edges[:,k]]


def change(edges,rng):
    """Symmetric graph moves at unchanged site capacities."""
    n=len(edges)
    updated = edges.copy()
    i=rng.integers(4,size=n)
    j=(i+1+rng.integers(3,size=n))%4
    op=rng.random(n)
    swap=np.flatnonzero(op<.68)
    p,q = updated[swap,i[swap]],updated[swap,j[swap]]
    transfer = lambda p: (p//25%8)*25+p%5
    delta = transfer(p)-transfer(q)
    updated[swap,i[swap]]=p-delta
    updated[swap,j[swap]]=q+delta
    flip=np.flatnonzero((op>=.68)&(op<.9))
    e=updated[flip,i[flip]]
    patch=(e//25%8-e//200%8)*175+(e%5-e//5%5)*4
    updated[flip,i[flip]]=e+patch
    timing=np.flatnonzero(op>=.9)
    updated[timing]=(updated[timing]+1600)%3200
    return updated


def choose(edges,g,tab,ref,rng,stage,work):
    take=rng.choice(len(edges),PANEL,replace=False)
    active=edges[take]
    z=(counts(tab,active)*g[take,None]).astype('f')
    z-=z.mean(axis=0)
    variance=(z*z).mean(axis=0)
    work['probe_particles']+=int(z.size)
    work['auxiliary_particles']+=PANEL*48
    y=(counts(ref[:,::4],active)*g[take,None]).astype('f')
    y-=y.mean(axis=0)
    cov=y.T@z/PANEL
    gain=(cov*cov).mean(axis=0)/(variance+SIGMA2)
    if stage<6:
        # Early rows value uncertainty about the directed links.
        tags=np.sort(active//25,axis=1)
        _,tag=np.unique(tags,axis=0,return_inverse=True)
        sep=np.eye(int(tag.max())+1,dtype='f')[tag]
        means=sep.T@z
        between=(means**2/sep.sum(axis=0)[:,None]).sum(axis=0)/PANEL
        score=between/(SIGMA2+np.maximum(0,variance-between))
        rank=score/(score.max()+1e-6)+.15*gain/(gain.max()+1e-6)
    else:
        rank=gain
    return int(np.argmax(rank))


def medoid(edges,g,measured,y,ref,work):
    """Approximate posterior expected hit rate under public unlabelled design."""
    values=counts(measured,edges).astype(float)
    fit=np.clip((values@y)/(values**2).sum(axis=1),-1.15,1.15)
    future=counts(ref,edges).astype(float)
    work['decision_particles']+=int(future.size)
    target=future*g[:,None]
    preds=future*fit[:,None]
    score=np.zeros(len(edges))
    for sample,pred in zip(target.T,preds.T):
        sorted_values=np.sort(sample)
        lower=np.searchsorted(sorted_values,pred-2)
        upper=np.searchsorted(sorted_values,pred+2,side='right')
        score+=(upper-lower)/len(edges)-.005*(pred-sample.mean())**2
    return unpack(edges[np.argmax(score)])


def run(port):
    words=[]
    replies=[]
    work=Counter()
    def ask(w):
        if len(words)>=32 or not 1<=len(w)<=6:
            raise ValueError('measurement limit')
        replies.append(float(port(list(w))))
        words.append(list(w))
    for w in OPEN+SOLO:
        ask(w)
    orientation=1 if sum(replies[2:])>0 else -1
    y=orientation*np.array(replies)
    graph,options,features,refs=library()
    top,capacity,ordinary=init(y,graph)
    work['graph_gain']=int(top.size)
    work['library_lines']=len(options)+refs.shape[1]
    work['library_entries']=SPECIAL*(len(options)+refs.shape[1])
    work['edge_gains']=int(capacity.size)
    choices={}
    tape=dict(x=words,y=replies,choices=choices,work=work,control=ordinary)
    if ordinary>.5:
        ask(CHEAP)
        ratio=orientation*replies[-1]/float(np.mean(y[2:10]))
        kind=('Keep' if orientation==1 else 'Flip') if ratio>.81 else 'Local'
        while len(words)<32:
            ask([16]*6)
            if len(words) in (16,32):
                choices[str(len(words))]=[kind,[],[]]
        return tape
    rng=np.random.default_rng(702315)
    draw=sample(top.ravel(),rng,N)
    proposal=graph[draw//len(GRID)]
    slot=draw%len(GRID)
    selected_capacity=sample(capacity[proposal,slot[:,None]],rng)
    edges=25*proposal+selected_capacity
    paid=table(words)
    condition,previous=update(paid,y,edges)
    work['integrated_rows']=N*10
    for stage in range(22):
        g=GRID[sample(condition,rng)]
        option=choose(edges,g,features,refs,rng,stage,work)
        ask(options[option])
        y=orientation*np.array(replies)
        paid=np.column_stack((paid,features[:,option]))
        updated,likelihood=update(paid,y,edges)
        weight=likelihood-previous
        picked=sample(np.exp(weight-weight.max()),rng,N)
        edges=edges[picked]
        g=GRID[sample(updated[picked],rng)]
        refresh(paid,y,edges,g,rng)
        work['conditional_options']+=4*25*N
        work['conditional_rows']+=4*25*N*len(y)
        condition,previous=update(paid,y,edges)
        proposals=change(edges,rng)
        newp,newscore=update(paid,y,proposals)
        accept=np.log(rng.random(N))<newscore-previous
        edges[accept]=proposals[accept]
        condition[accept]=newp[accept]
        previous[accept]=newscore[accept]
        work['graph_moves']+=N
        work['accepted']+=int(accept.sum())
        work['integrated_rows']+=3*N*len(y)
        if len(words) in (16,32):
            g=GRID[sample(condition,rng)]
            choices[str(len(words))]=medoid(edges,g,paid,y,refs,work)
    return tape
