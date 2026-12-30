"""Distill the conditional winner distribution into a single integer D01 graph."""
from hashlib import sha256
import json
import math

import numpy as np

from bookflow.compile import Emitter
from lab.graph import check
from matchup import features
from matchup.duo_inverse import draw

WIDTH = len(features.LINKS)
RADIX = 512
LIMIT = 8191*RADIX


def validate(spec):
    check(type(spec) is dict and set(spec)=={'base','edges','bias'})
    check(type(spec['base']) is type(spec['bias']) is int and spec['bias']>=0)
    edges = spec['edges']
    check(type(edges) is list and len(edges)==WIDTH and all(type(c) is int for c in edges))
    bound = 80*abs(spec['base'])+10*sum(abs(c) for c in edges)+spec['bias']
    check(bound<=LIMIT)
    return bound


def quantize(values,bias=0.5,scale=16384):
    """Round real link weights (unit nominal weight) to a safe integer lattice."""
    v = np.asarray(values,dtype=np.float64)
    check(v.shape==(WIDTH,) and np.isfinite(v).all() and np.isfinite(bias) and bias>=0)
    check(type(scale) is int and scale>0)
    # Reserve a half-unit of rounding error for every weighted coefficient.
    norm = 80+10*float(np.abs(v).sum())+float(bias)
    scale = min(scale,int((LIMIT-5*WIDTH-1)/norm))
    check(scale>=1)
    spec = dict(base=scale,edges=np.rint(v*scale).astype(int).tolist(),
                bias=round(float(bias)*scale))
    validate(spec)
    return spec


def coefficients(spec):
    validate(spec)
    return np.array([spec['base'],*spec['edges'],spec['bias']],np.int64)


def predict(spec,queries):
    """Raw decisions, before the caller's separate polarity refit."""
    c = coefficients(spec)
    total,links = features.matrix(queries)
    return (total.astype(np.int64)*c[0]+links@c[1:-1]+c[-1]>=0).astype(np.int8)


def build(spec):
    """Compile an exact signed score on matchup.compile.encode(A,B)."""
    bound = validate(spec)
    direct = [spec['base']*x.bit_count() for x in range(256)]
    lag = [[0]*256 for _ in range(8)]
    for (i,j,d),w in zip(features.LINKS,spec['edges'],strict=True):
        if not w:
            continue
        target = lag[i] if d else direct
        mask = (1<<j) if d else (1<<j)|(1<<i)
        for x in range(256):
            if x&mask==mask:
                target[x] += w

    e = Emitter()
    token = e.node('input')
    high0,low0 = divmod(spec['bias'],RADIX)
    high,low = e.cell(high0),e.cell(low0)
    q,r = e.read(high),e.read(low)
    prev = None
    terms = 0
    # A table encodes the local score on a single shift. Delayed terms
    # sharing a source are gated together by one previous activity bit.
    for i,local in enumerate([direct]+lag,-1):
        if not any(local):
            continue
        signed = local+[-x for x in local]+[0]
        a = e.gather(token,[x//RADIX for x in signed])
        b = e.gather(token,[x%RADIX for x in signed])
        if i>=0:
            if prev is None:
                cell = e.cell(512)
                prev = e.read(cell)
                e.write(cell,token)
            active = e.gather(prev,[(x>>i)&1 for x in range(512)]+[0])
            on = e.eq(active,e.literal(1))
            a = e.choose(on,a,e.literal(0))
            b = e.choose(on,b,e.literal(0))
        q,r = e.add(q,a),e.add(r,b)
        terms += 1
    # Euclidean division also handles negative increments. Keep the
    # remainder nonnegative, so the high digit determines the sign.
    size = (terms+1)*(RADIX-1)+1
    q = e.add(q,e.gather(r,[i//RADIX for i in range(size)]))
    e.write(high,q)
    e.write(low,e.gather(r,[i%RADIX for i in range(size)]))
    span = (bound+RADIX-1)//RADIX
    return e.finish(e.gather(e.node('affine',q,1,span),[0]*span+[1]*(span+1)))



TRAIN, VALID, AUDIT = 16384,8192,4096
DESIGN = 54710611


def digest(data):
    return sha256(json.dumps(data,separators=(',',':'),sort_keys=True).encode()).hexdigest()


def design_prediction(graphs,log):
    """Expected hard labels on public synthetic comparisons, plus design matrix."""
    rng = np.random.default_rng(DESIGN)
    queries = rng.integers(0,256,(TRAIN+VALID+AUDIT,2,10),dtype=np.int16)
    nominal,x = features.matrix(queries)
    coefficients,counts = np.unique(graphs,axis=0,return_counts=True)
    # Exact integer products and sums here are all representable in float32.
    w = coefficients.astype(np.float32)
    z = np.ascontiguousarray(x,np.float32)
    prob = np.empty(len(x),int)
    width = max(1,2**21//len(w))
    count = counts.astype(np.float32)
    for j in range(0,len(x),width):
        pay = w@z[j:j+width].T
        pay += nominal[None,j:j+width]
        prob[j:j+width] = count@(pay>=0).astype(np.float32)
    log.update(train=TRAIN,validation=VALID,audit=AUDIT,design_seed=DESIGN,
               distinct=len(w),teacher_votes=len(w)*len(x),teacher_products=len(w)*len(x)*WIDTH,
               teacher_block_entries=min(width,len(x))*len(w),teacher_digest=digest(prob.tolist()))
    return np.column_stack((nominal,x,np.ones(len(x),np.int16))),prob


def fit_logit(x,y,start,weights,log,steps=6):
    """Damped Newton steps on conditional soft labels, regularized toward start."""
    theta = start.copy()
    penalty = 0.0002*len(y)
    for _ in range(steps):
        z = x@theta
        p = 1/(1+np.exp(-np.clip(z,-40,40)))
        gradient = x.T@(weights*(p-y))+penalty*(theta-start)
        fisher = x.T@(x*(weights*p*(1-p))[:,None])
        fisher.flat[::len(theta)+1] += penalty
        change = np.linalg.solve(fisher,gradient)
        theta -= change/max(1.0,np.linalg.norm(change)/4)
        log['newton_steps'] += 1
    return theta


def conditional(rows,w,log):
    """Marginalize all feasible one-term replacements, for each deletion."""
    nominal,x = features.matrix([[a,b] for a,b,y in rows])
    _,labels = features.signals(rows)
    ids = np.flatnonzero(w) % WIDTH
    check(len(ids)==6*len(w))
    g = np.repeat(np.arange(len(w)),6)
    # Removing a uniformly drawn edge fixes its delay flag because the
    # admissible totals are 0 and 3. Signs and orientation remain free.
    group,lag = features.GROUP,features.SITES[:,2]
    busy = np.zeros((len(w),28),bool)
    busy[g,group[ids]] = True
    available = ~busy[g]
    available[np.arange(len(g)),group[ids]] = True
    plus = available[:,group] & (lag[ids,None]==lag)
    minus = plus.copy()
    response = nominal+w@x.T
    remaining = response[g]-w[g,ids,None]*x.T[ids]
    plus,minus = np.ascontiguousarray(plus),np.ascontiguousarray(minus)
    for k,y in enumerate(labels):
        if y:
            plus &= x[k]>=-remaining[:,k,None]
            minus &= x[k]<=remaining[:,k,None]
        else:
            plus &= x[k]<-remaining[:,k,None]
            minus &= x[k]>remaining[:,k,None]
    count = plus.sum(1)+minus.sum(1)
    check(count.min()>=1)
    log.update(replacement_sites=len(g),replacement_options=int(count.sum()),
               replacement_checks=len(g)*WIDTH*2*len(rows))
    return (1/count)@(plus.astype(float)-minus)/len(w)


def generate(x,votes,mean,size,log,alternative):
    """Compare a mean score to log odds, then concentrate fitting near ties."""
    yield 'base',quantize(np.zeros(WIDTH),0,1)
    if alternative is not None:
        yield 'conditional',quantize(alternative)
        yield 'mixed',quantize((mean+alternative)/2)
    yield 'mean',quantize(mean)
    yield 'unshifted',quantize(mean,0)
    x = x[:TRAIN].astype(float)
    y = votes[:TRAIN]/size
    start = np.r_[1.,mean,0.5]
    global_fit = fit_logit(x,y,start,np.ones(TRAIN),log)
    for label,temperature in [('logit',None),('local',1.0),('boundary',0.35)]:
        if temperature is None:
            theta = global_fit
        else:
            # The continuation treats the previous score as a proposal for
            # which comparisons are likely to change the final integer bit.
            margin = x@theta/max(theta[0],1.e-4)
            weight = 1/(1+(margin/temperature)**2)
            theta = fit_logit(x,y,theta,weight,log,steps=4)
        if theta[0]<1.e-4:
            continue
        scaled = theta/theta[0]
        intercept = max(0.,float(scaled[-1]))
        yield label,quantize(scaled[1:-1],intercept)
        yield label+'_half',quantize(scaled[1:-1],0.5)


def project(graphs,rows=None):
    """Use only supplied graph draws. No task labels or evaluator responses."""
    check(type(graphs) is list and 1<=len(graphs)<=16384)
    w = np.stack([features.weights(g) for g in graphs])
    log = dict(samples=len(w),newton_steps=0,teacher_votes=0,teacher_products=0)
    if (w==w[0]).all():
        log.update(chosen='unanimous_draws',distinct=1)
        spec = quantize(w[0],0,1)
    else:
        x,votes = design_prediction(w,log)
        alternative = conditional(rows,w,log) if rows is not None else None
        options = dict(generate(x,votes,w.mean(0),len(w),log,alternative))
        names = list(options)
        key = np.stack([coefficients(d) for d in options.values()])
        response = x[TRAIN:]@key.T>=0
        correct = np.where(response,votes[TRAIN:,None],len(w)-votes[TRAIN:,None])
        validation = correct[:VALID].sum(0)
        selected = names[int(validation.argmax())]
        spec = options[selected]
        audit = correct[VALID:].sum(0)
        log.update(chosen=selected,validation_hits=dict(zip(names,validation.tolist())),
                   audit_hits=dict(zip(names,audit.tolist())),candidate_digest=digest(options),
                   audit_majority=int(np.maximum(votes[-AUDIT:],len(w)-votes[-AUDIT:]).sum()),
                   comparison_products=int(key.size*(VALID+AUDIT)),candidates=len(options),
                   normal_matrix_products=log['newton_steps']*TRAIN*(WIDTH+2)**2)
    log.update(nonzero=sum(bool(t) for t in spec['edges']),spec=digest(spec))
    return spec,log


def solve(rows,*,size=4096,seed=704615,shortcut=True):
    graphs,info = draw(rows,size=size,seed=seed,shortcut=shortcut)
    spec,stats = project(graphs or [[]],rows)
    stats['posterior'] = info
    return spec,stats
