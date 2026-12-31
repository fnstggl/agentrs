"""Build executable shared-memory assignments from constraints on grouped probes."""
import numpy as np
from work.route import digest,canonical
from .prefill import NEUTRAL,OBSERVED,FLAT,validate
from .infix import TABLE,check

MODES = ('last','total')
FLAGS = ((np.arange(8)[:,None] >> np.arange(3)) & 1).astype(bool)


def unpack(x,y):
    check(len(x)==len(y) and 2<=len(x)<=32 and x[:2]==[[1],[1,12]])
    check(y[0] in (1,5) and all(type(z) is int and 0<=z<=6 for z in y))
    rev = y[0]==5
    target = 6-np.asarray(y) if rev else np.asarray(y)
    shift = TABLE[:7,1,5].tolist().index(int(target[1]))
    n = len(x)-2
    keys = np.zeros((n,3),dtype=int)
    values = np.zeros((n,3),dtype=int)
    read = np.zeros(n,dtype=int)
    fresh = np.zeros((n,3),dtype=bool)
    for i,w in enumerate(x[2:]):
        check(4<=len(w)<=6 and 0<=w[0]<7 and 154<=w[-1]<175)
        k = read[i] = w[-1]-154
        check(w[-2]==NEUTRAL[k%7])
        for j,c in enumerate(w[1:-2],6-len(w)):
            check(7<=c<154)
            keys[i,j],values[i,j] = divmod(c-7,7)
            fresh[i,j] = True
    return rev,shift,keys,values,read,fresh,target[2:]


def run_mode(total,mask,values):
    if total:
        return np.minimum(6,(mask*values).sum(-1))
    out = 0
    for j in range(3):
        out = np.where(mask[...,j],values[...,j],out)
    return out


def fields(keys,values,read,fresh,target,width=21,slots=7):
    """Isolated link evidence under each law. No approximation to a host label."""
    check(keys.shape==values.shape==fresh.shape==(len(read),3))
    x = np.zeros((2,width,width,7),dtype=np.float64)
    p = 1./slots
    for t,r in enumerate(read):
        valid = (~FLAGS[:,~fresh[t]]).all(1)
        cols = {}
        for j in np.flatnonzero(fresh[t]):
            u = keys[t,j]
            if u in cols:
                valid &= FLAGS[:,j]==FLAGS[:,cols[u]]
            else:
                cols[u] = j
        prior = valid*np.where(FLAGS[:,list(cols.values())],p,1-p).prod(1)
        check(abs(prior.sum()-1)<1.e-8)
        for law in (0,1):
            v = run_mode(law,FLAGS,values[t])
            options = prior*(OBSERVED[r%7,v]==target[t])
            z = options.sum()
            for u,j in cols.items():
                a = options[FLAGS[:,j]].sum()
                b = options[~FLAGS[:,j]].sum()
                llr = np.clip(np.log((a/p+1.e-10)/(b/(1-p)+1.e-10)),-6.,6.) if z else 0.
                x[law,u,r] += [llr,1,int(a>0 and b==0),int(a==0 and b>0),int(z==0),
                               max(-12.,np.log(z+1.e-10)),a/z if z else 0.]
    return x


def relation(logits,slots):
    # Marginalize the writer-to-address link, shared or independent.
    def marginal(x):
        return np.log1p(np.expm1(x)/slots)
    ref = marginal(logits).sum(0)
    a = marginal(logits[:,:,None]+logits[:,None,:]).sum(0)
    return a-ref[:,None]-ref[None,:]


def sample_readers(affinity,rng,size):
    n = len(affinity)
    check(n%3==0)
    available = np.ones((size,n),dtype=bool)
    ri = np.arange(size)
    new = np.full((size,n),-1,dtype=np.int16)
    for label in range(n//3):
        bias = 0
        for _ in range(3):
            proposal = rng.gumbel(size=(size,n))+bias
            j = np.where(available,proposal,-np.inf).argmax(1)
            new[ri,j] = label
            available[ri,j] = False
            bias = bias+affinity[j]
    return new


def sample_writers(readers,logits,rng):
    size,n = readers.shape
    slots = n//3
    scores = np.stack([(readers==j)@logits.T for j in range(slots)],axis=2)
    costs = scores+rng.gumbel(size=scores.shape)
    w = costs.argmax(2).astype(np.int16)
    ri = np.arange(size)[:,None]
    count = (w[:,:,None]==np.arange(slots)).sum(1)
    current = costs[ri,np.arange(n),w]
    repairs = 0
    for j in range(slots):
        misses = np.flatnonzero(count[:,j]==0)
        if not len(misses):
            continue
        safe = count[ri,w]>1
        ix = np.where(safe,current-costs[:,:,j],np.inf).argmin(1)[misses]
        count[misses,w[misses,ix]] -= 1
        w[misses,ix] = j
        count[misses,j] += 1
        repairs += len(misses)
    check(count.min()>0)
    return w,repairs


def price(w,r,items,total,edge):
    keys,values,read,fresh,y = items
    sources = w[:,keys]
    dest = r[:,read]
    selected = (sources==dest[:,:,None])&fresh
    supplied = run_mode(total,selected,values)
    result = OBSERVED[read%7,supplied]
    loss = np.abs(result-y).sum(1)
    prior = np.where(w[:,:,None]==r[:,None,:],edge,0.).sum((1,2))
    return loss,prior


def identify(w,r):
    # Each address is named by its earliest reader.
    n = r.shape[1]
    label = (r[:,:,None]==np.arange(n//3)).argmax(1)
    i = np.arange(len(w))[:,None]
    return np.hstack((label[i,w],label[i,r])).astype('u1')


def construct(law,items,edge,proposal,affinity,size=128,rounds=8):
    rng = np.random.default_rng(16596350+law)
    selected = None
    records = []
    seen = set()
    row = np.arange(size)
    for step in range(rounds+1):
        if not step:
            readers = sample_readers(affinity,rng,size)
        else:
            # A quarter fresh partitions. Mutate half with a balanced swap.
            readers = r.copy()
            s = size//4
            readers[:s] = sample_readers(affinity,rng,s)
            i = row[s:s+size//2]
            a,b = rng.integers(readers.shape[1],size=(2,len(i)))
            readers[i,a],readers[i,b] = readers[i,b],readers[i,a]
        writers,repairs = sample_writers(readers,proposal,rng)
        loss,prior = price(writers,readers,items,law,edge)
        ids = identify(writers,readers)
        duplicate = len(seen)
        seen.update(m.tobytes() for m in ids)
        duplicate += len(ids)-len(seen)
        if step:
            yes = (loss<best)|((loss==best)&(prior>tie))
            yes[:size//4] = True
        else:
            yes = np.ones(size,dtype=bool)
            r,w,best,tie = readers.copy(),writers.copy(),loss.copy(),prior.copy()
        r[yes],w[yes],best[yes],tie[yes] = readers[yes],writers[yes],loss[yes],prior[yes]
        ix = int(np.lexsort((-prior,loss))[0])
        score = (int(loss[ix]),-float(prior[ix]))
        if selected is None or score<selected[:2]:
            selected = (*score,[MODES[law],0,writers[ix].tolist(),readers[ix].tolist()],step,ix)
        records.append(dict(price=digest(loss.astype('<i4').tobytes()),choices=digest(ids.tobytes()),
                            fit=int((loss==0).sum()),duplicate=duplicate,accepted=int(yes.sum()),
                            repairs=repairs,best=score[0]))
    validate(selected[2])
    return selected,records


def infer(x,y,mode='local',scores=None):
    flag,shift,*items = unpack(x,y)
    check(mode in ('random','local','learned'))
    default = TABLE[(items[2]+shift)%7,NEUTRAL[items[2]%7],0]
    loss = int(np.abs(items[-1]-default).sum())
    receipt = dict(prefix=digest(canonical([x,y])),flag=flag,shift=shift,flat=loss,cost=loss,history=[])
    if shift or loss==0:
        check(not shift or loss==0)
        return ['flat',shift,[],[]],receipt
    detail = fields(*items)
    chosen = None
    for law in (0,1):
        edge = np.clip(detail[law,:,:,0],-10,10)
        proposal = edge if mode=='local' else np.zeros_like(edge)
        affinity = relation(proposal,7)
        if mode=='learned':
            proposal,affinity = scores[law]
        point,record = construct(law,items,edge,proposal,affinity)
        receipt['history'].append(dict(rounds=record,paid=point[0],tie=point[1],location=list(point[3:])))
        if chosen is None or point[:2]<chosen[:2]:
            chosen = point
    receipt['cost'] = chosen[0]
    return chosen[2],receipt
