"""Conditional completion, repair and projection for a public quotation transcript."""
from itertools import combinations
from functools import lru_cache
import ctypes as ct
import numpy as np
from .constraints import aligned,infer,compact
from .design import reply
from .records import digest,canonical,require,CACHE

STAGES = ('random','single','group','deep')
SETS = np.array([[0,*z,*[w for w in range(1,8) if w not in z]] for z in combinations(range(1,8),3)])
PAIR = np.array(list(combinations(range(6),2)))
VOTES = (np.argsort(SETS)//4)
COMPAT = (VOTES[:,:,None]==VOTES[:,None,:]).reshape(35,64).astype(np.float64)*.5


@lru_cache(1)
def native():
    f = ct.CDLL(str(CACHE/'repair.so')).repair
    f.argtypes = [ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p,
                  ct.c_int,ct.c_uint32,ct.c_void_p]
    f.restype = ct.c_int
    return f


def repair(state,mats,limit=80,seed=819):
    require(mats.dtype==np.uint8 and mats.flags.c_contiguous and mats.shape[1:]==(24,24),'storage')
    ids,mask = (np.ascontiguousarray(state[k],np.int32) for k in ('index','masks'))
    fixed = np.ascontiguousarray(state['fixed'],np.int8)
    require(ids.shape==(len(mask),3) and fixed.shape==(24,24),'indices')
    work = np.zeros((len(mats),6),np.int32)
    err = native()(len(mats),mats.ctypes.data,len(ids),ids.ctypes.data,mask.ctypes.data,
                   fixed.ctypes.data,limit,seed,work.ctypes.data)
    require(err==0,'repair '+str(err))
    known = fixed>=0
    require((mats.sum(2)==12).all() and (fixed[known]==mats[:,known]).all(),'repair invariants')
    addr = np.pad(mats.reshape(len(mats),-1),((0,0),(0,1)))
    code = (addr[:,ids]*np.array([1,2,4],np.uint8)).sum(2,dtype=np.int32)
    losses = (((mask>>code)&1)==0).sum(1)
    require((work[:,1]==losses).all() and (work[:,0]>=losses).all(),'predicate losses')
    return work


def affinity(f):
    known = (f!=-1).astype(float)
    signs = known*(2*f-1)
    total = known@known.T
    same = (total+signs@signs.T)*.5
    ans = same*np.log(122/72)+(total-same)*np.log(22/72)
    np.fill_diagonal(ans,0)
    return ans


def partitions(r,sim,count):
    order = r.permuted(np.broadcast_to(np.arange(24),(count,24)),axis=1).reshape(count,6,4)
    batch = np.arange(count)
    for temp in (2.,1.,0.):
        for a,b in r.permutation(PAIR):
            views = order[:,[a,b]].reshape(count,8)
            edges = sim[views[:,:,None],views[:,None,:]].reshape(count,64)
            potential = edges@COMPAT.T
            if temp:
                potential += temp*r.gumbel(size=potential.shape)
            pick = potential.argmax(1)
            order[:,[a,b]] = views[batch[:,None],SETS[pick]].reshape(count,2,4)
    require(np.all(np.sort(order.reshape(count,24))==np.arange(24)),'partitions')
    return order


def generate(state,count,mode,seed):
    rng = np.random.default_rng(seed)
    fixed = state['fixed']
    score = np.zeros((count,24,24))
    grouped = mode in ('group','deep')
    if grouped:
        order = partitions(rng,affinity(fixed),count)
        signed = (fixed!=-1)*(2*fixed-1)
        blocks = signed[order].sum(2)
        owner = np.argsort(order.reshape(count,24))//4
        score = np.log(11)*(blocks[np.arange(count)[:,None],owner]-signed)
    priority = score+rng.gumbel(size=score.shape)
    priority = np.where(fixed<0,priority,np.where(fixed,1.e6,-1.e6))
    mats = np.ascontiguousarray(priority.argsort(2).argsort(2)>=12,np.uint8)
    bills = repair(state,mats,limit=0 if mode=='random' else 80,seed=seed)
    return mats,dict(seen=state['seen'],passes=state['passes'],predicates=len(state['index']),
                partition_tests=45*35*count if grouped else 0,
                partition=digest(order.astype(np.int8).tobytes()) if grouped else None,
                predicted=digest(score.tobytes()),bill=bills.sum(0).tolist(),
                consistent=int((bills[:,1]==0).sum()))


def proposals(mats,laws,x):
    p = np.zeros((len(mats),25,25),np.int16)
    p[:,1:,1:]=mats
    return reply(p,laws.reshape(-1,1),x).astype(np.int8)


@lru_cache(1)
def proxy():
    rng = np.random.default_rng(991047)
    x = rng.integers(1,25,size=(64,44))
    for i in range(32,64):
        x[i]=rng.choice(rng.choice(np.arange(1,25),8,replace=False),44)
    return x


def project(mats,laws,loss):
    pool,seen = [],set()
    for i,row in enumerate(mats):
        key = (bool(laws[i]),row.tobytes())
        if key in seen:
            continue
        seen.add(key)
        if loss[i]==loss.min():
            pool.append(i)
    pred = proposals(mats[pool],laws[pool],proxy())
    require(1<=pred.min()<=pred.max()<=4,'hypothesis range')
    counts = np.array([(pred==n).sum(0) for n in range(1,5)])
    value = np.zeros(len(pool),np.int64)
    for n,t in enumerate(counts,1):
        value += ((pred==n)*t).sum((1,2))
    return pool[int(value.argmax())],dict(pool=pool,agreement=value.tolist(),
              proxy_frames=pred.size,duplicates=len(mats)-len(seen))


def codes(mats,laws,loss):
    weights = 1<<np.arange(24)
    masks = mats@weights
    return [[int(c),int(k),''.join(f'{int(q):06x}' for q in row)]
            for c,k,row in zip(laws,loss,masks)]


def spec(mat,law):
    return dict(kind='optimal' if law else 'suffix',matrix=mat.tolist())


def solve(x,y,method):
    require(method in STAGES,'mode')
    a,d = aligned(x,y)
    basic = compact(a,d)
    if basic:
        return basic,basic,dict(control=basic)
    states = infer(a,d)
    require(states,'no modes')
    count = 256 if method=='deep' else 64
    data,log,flags = [],{},[]
    for kind,state in states.items():
        mats,info = generate(state,count,method,882401+len(x)*3+int(kind=='suffix'))
        data.append(mats)
        flags.extend([kind=='optimal']*count)
        log[kind] = info
    mats = np.concatenate(data)
    laws = np.array(flags)
    loss = (proposals(mats,laws,a)!=d).sum((1,2))
    require(sum(t['consistent'] for t in log.values())==int((loss==0).sum()),'outcome check')
    first = int(np.argmin(loss))
    best,report = project(mats,laws,loss)
    report.update(modes=log,first=first,pick=best,errors=int(loss[best]),bank=codes(mats,laws,loss))
    return spec(mats[best],laws[best]),spec(mats[first],laws[first]),report
