"""Profile ordinary pair models. This module has no host or scoring access."""
from itertools import permutations
from random import Random
import numpy as np
from lab.graph import check
from work.route import digest,canonical

KINDS = ('Direct','Transit')
BASIC = ('Keep','Local')
PAIRS = np.array([p for p in permutations(range(8)) if p[0]<p[2]<p[4]<p[6]],np.int32)
TEMPLATE = 25*(PAIRS[:,::2]*8+PAIRS[:,1::2])
MATCH = np.concatenate([TEMPLATE,TEMPLATE+1600])
check(MATCH.shape==(3360,4))
GRID = np.arange(25)
SOURCE = np.arange(3200)//200%8
SINK = np.arange(3200)//25%8
LEFT = np.arange(3200)//5%5+2
RIGHT = np.arange(3200)%5+2
DELAY = np.arange(3200)>=1600


def decode(row):
    idx = np.asarray(row)
    k = int(idx[0]>=1600)
    check((DELAY[idx]==k).all())
    cap = [0]*8
    pairs = []
    for j in idx:
        a,b = int(SOURCE[j]),int(SINK[j])
        cap[a],cap[b] = int(LEFT[j]),int(RIGHT[j])
        pairs.append([a,b])
    check(min(cap)>=2)
    return [KINDS[k],cap,pairs]


def encode(model):
    k,c,p = model
    return np.array([1600*KINDS.index(k)+25*(8*i+j)+5*(c[i]-2)+c[j]-2 for i,j in p])


def library(x):
    # Counterfactual runoff at the two endpoints. Do not flush in transit on padding.
    check(1<=len(x)<=256 and all(1<=len(w)<=14 for w in x))
    size = np.array(list(map(len,x)))
    data = np.zeros((size.max(),len(x)),np.int16)
    for r,w in enumerate(x):
        check(all(type(t) is int and 0<=t<144 for t in w))
        data[:len(w),r] = w
    cap_l,cap_r = LEFT[:,None].astype('i2'),RIGHT[:,None].astype('i2')
    i,j = SOURCE[:,None],SINK[:,None]
    lag = DELAY[:,None]
    a = h = pipe = total = np.zeros((3200,len(x)),np.int16)
    mass = np.zeros(len(x),np.int16)
    local = np.zeros_like(mass)
    tray = np.zeros((8,len(x)),np.int16)
    for t,n in enumerate(data):
        v,d,site = (n%18)//2,n%2,n//18
        live = t<size
        mass += v
        tray = np.maximum(tray-d,0)+v*(site==np.arange(8)[:,None])
        local += np.maximum(tray-4,0).sum(0).astype(np.int16)*live
        tray = np.minimum(tray,4)
        a = np.maximum(a-d,0)+v*(i==site)
        out = np.maximum(a-cap_l,0)
        a = np.minimum(a,cap_l)
        h = np.maximum(h-d,0)+v*(j==site)+np.where(lag,pipe,out)
        pipe = out
        total += np.maximum(h-cap_r,0)*live
        h = np.minimum(h,cap_r)
    return total.astype(float),np.stack([mass,local]).astype(float)


def responses(tables,models):
    edge,base = tables
    return np.array([base[BASIC.index(m[0])] if not m[1] else edge[encode(m)].sum(axis=0) for m in models])


def cost(z,y):
    ab = z@y
    aa = np.einsum('...i,...i->...',z,z)
    gain = np.where(ab<0,-1.,1.)*np.clip(np.abs(ab)/np.maximum(aa,1),.85,1.15)
    return (y@y)-2*gain*ab+gain*gain*aa


def polish(edge,y,start,groups,bill):
    """Block-coordinate minimization. Include current setting in every search."""
    ids = start.copy()
    base = (ids//25)*25
    values = edge[ids].sum(1)
    for group in groups:
        sub = np.array(group)
        old = ids[:,sub]
        proposal = (GRID[:,None] if len(group)==1 else np.stack(
            [np.repeat(GRID,25),np.tile(GRID,25)],axis=1))
        ix = base[:,None,sub]+proposal[None,:,:]
        fixed = values-edge[old].sum(1)
        trial = fixed[:,None,:]+edge[ix[:,:,0]]
        if len(group)==2:
            trial += edge[ix[:,:,1]]
        scores = cost(trial,y)
        best = scores.argmin(axis=1)
        values = trial[np.arange(len(ids)),best]
        ids[:,sub] = ix[np.arange(len(ids)),best]
        bill['tested'] += scores.size
    bill['tested'] += len(values)
    return ids,cost(values,y)


def search(x,replies,buy=False):
    y = np.asarray(replies,float)
    check(2<=len(x)==len(y)<=32 and np.isfinite(y).all())
    edge,control = library(x)
    base = [[k,[],[]] for k in BASIC]
    cb = cost(control,y)
    bill = dict(tested=2,words=len(y),features=3202,profile_rows=0)
    start = MATCH+12
    forward = [(i,) for i in range(4)]
    a,d = polish(edge,y,start,forward,bill)
    order = np.argsort(d,kind='stable')
    if buy:
        models = base+[decode(v) for v in a[order[:32]]]
        bill['commit'] = digest(canonical(models))
        return models,(edge,control),bill
    random = MATCH+np.random.default_rng(201889).integers(25,size=MATCH.shape)
    scores = cost(edge[random].sum(1),y)
    fixed = cost(edge[start].sum(1),y)
    bill['tested'] += len(scores)+len(fixed)
    b,h = polish(edge,y,a,forward*2,bill)
    c,l = polish(edge,y,start,forward[::-1]*3,bill)
    all_rows = np.vstack([a,b,c,random,start])
    all_cost = np.concatenate([d,h,l,scores,fixed])
    # Remove identical capacity assignments for the joint shortlist, keeping best order.
    seen = set()
    shortlist = []
    for idx in np.argsort(all_cost,kind='stable'):
        key = tuple(all_rows[idx])
        if key not in seen:
            seen.add(key)
            shortlist.append(idx)
        if len(shortlist)==64:
            break
    j,v = polish(edge,y,all_rows[shortlist],[(i,t) for i in range(4) for t in range(i+1,4)],bill)
    solutions = dict(mass=base[0],local=base[1],library=base[cb.argmin()],
                     fixed=decode(start[fixed.argmin()]),single=decode(random[0]))
    for tag,mat,loss in [('random',random,scores),('one',a,d),('three',b,h),('reverse',c,l),('joint',j,v)]:
        solutions[tag] = decode(mat[loss.argmin()])
    candidates = list(solutions.values())
    z = responses((edge,control),candidates)
    residual = cost(z,y)
    bill['tested'] += len(residual)
    solutions['pooled'] = candidates[residual.argmin()]
    bill['choice'] = list(solutions)[residual.argmin()]
    bill['selected_cost'] = residual.tolist()
    all_rows = np.vstack([all_rows,j])
    all_cost = np.concatenate([all_cost,v])
    bill['profile_rows'] = int(len(all_rows))
    bill['order'] = digest(all_rows.astype('<i4').tobytes()+all_cost.astype('<f8').tobytes())
    return solutions,bill


def rounds():
    team = list(range(8))
    words = []
    for _ in range(7):
        for i in range(4):
            a,b = team[i],team[7-i]
            words.append([18*a+17,18*b+17]*3)
        team = team[:1]+team[-1:]+team[1:-1]
    return words+[[w[1],w[0]]*3 for w in words]


def ask_more(x,y,rng):
    models,table,costs = search(x,y,True)
    schedule = [[18*i+17,18*j+17]*3 for i,j in permutations(range(8),2)]
    choices = schedule+[[rng.randrange(144) for _ in range(6)] for _ in range(72)]
    z = responses(table,models)
    h = np.einsum('ij,ij->i',z,z)
    scales = np.clip((z@np.array(y))/np.maximum(h,1),-1.15,1.15)
    scales[h==0]=1
    values = responses(library(choices),models)*scales[:,None]
    spread = values.var(axis=0)
    indices = np.argsort(-spread,kind='stable')[:2].tolist()
    costs.update(models=models,indices=indices,menu=digest(canonical(choices)),forecast=digest(canonical(values.tolist())),
                 selected=values[:,indices].tolist(),values=spread[indices].tolist())
    return [choices[i] for i in indices],costs


def acquire(ask,policy):
    check(policy in ('uniform','coverage','variance'))
    r = Random(78817)
    x = [[4],[22]]
    y = [ask(w.copy()) for w in x]
    logs = []
    while len(x)<32:
        if policy=='uniform':
            lines = [[r.randrange(144) for _ in range(6)]]
        elif len(x)<10:
            lines = [[18*(len(x)-2)+17]*6]
        elif policy=='coverage':
            lines = [rounds()[len(x)-10]]
        else:
            lines,info = ask_more(x,y,r)
            logs.append(info)
        y.extend(ask(w.copy()) for w in lines)
        x.extend(lines)
    return x,y,logs
