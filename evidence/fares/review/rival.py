"""A finite-population particle filter over partial ticket group assignments."""
import ctypes as ct
from functools import lru_cache
import hashlib
import json
import math
import os

import numpy as np

OPEN=[[3]*8,[3,0]*4]
METHOD='local-priority-1'
WIDTH=24576
DRAW=2048
LN72=math.log(72.)
COST_KEYS=('local_patterns','local_ratios','forced_errors','blocked','extended','factor_terms',
           'dropped','cuts','priorities','completed_keys','confirmation_orders','kept')


def sha(z):
    return hashlib.sha256(z if isinstance(z,bytes) else json.dumps(
        z,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


@lru_cache(None)
def native():
    lib=ct.CDLL(os.environ.get('FARES_RIVAL_LIB','work/.cache/fares/rival.so'))
    i,p,u=ct.c_int,ct.c_void_p,ct.c_uint64
    lib.filter.argtypes=[i,i,p,p,p,i,i,u,p,p,p,p]
    lib.filter.restype=i
    lib.matrix.argtypes=[i,i,i,p,p,p]
    lib.matrix.restype=None
    return lib


def checked(x,y):
    a=np.asarray(x)
    b=np.asarray(y)
    if not (a.dtype.kind in 'iu' and b.dtype.kind in 'iu' and a.shape==(len(x),8)
            and b.shape==(len(x),) and 2<=len(x)<=32 and a[:2].tolist()==OPEN
            and a.min()>=0 and a.max()<=95 and b.min()>=-8 and b.max()<=8
            and (b.min()>=0 or b.max()<=0)):
        raise ValueError('expected a calibrated common-sign tape')
    return np.ascontiguousarray(a,'u1'),np.ascontiguousarray(np.abs(b),'u1')


def fares(v,x):
    v=np.ascontiguousarray(v,'u1')
    x=np.ascontiguousarray(x,'u1')
    if not (v.ndim==x.ndim==2 and v.shape[1]==25 and len(v)>0 and x.size
            and v.max()<24 and v[:,0].max()<4 and x.max()<=95
            and v[v[:,0]>=2,1:].max(initial=0)<4 and x.shape[1]<=32):
        raise ValueError('bad model or order')
    result=np.empty((len(v),len(x)),'u1')
    native().matrix(len(v),*x.shape,v.ctypes.data,x.ctypes.data,result.ctypes.data)
    return result


def spec(v):
    mode=int(v[0])
    if mode<2:
        return [mode,int(v[1]),[]]
    groups=sorted(np.flatnonzero(v[1:]==c).tolist()for c in range(4))
    if any(len(row)!=6 for row in groups):
        raise ValueError('unbalanced')
    return [mode,0,groups]


def orderings(x,acquire=False):
    touch=[]
    scopes=[]
    for word in x.tolist():
        touched=set()
        for left,right in zip(word,word[1:]):
            if right%4!=3:
                touched.update((left//4,right//4))
        if touched:
            scopes.append(touched)
        touch.extend(i//4 for i in word if i//4 in touched)
    # Current graph incidence only. Untouched variables are filled uniformly.
    first=list(dict.fromkeys(touch))
    depth=len(first)
    def complete(v):
        return v+[i for i in range(24)if i not in v]
    if acquire:
        return depth,[complete(first)]
    plans=[complete(first)]
    for power in (2,1):
        placed=[]
        while len(placed)<depth:
            def key(t):
                return sum(1/len(q-set(placed))**power for q in scopes if t in q)
            placed.append(max((t for t in first if t not in placed),key=key))
        plans.append(complete(placed))
    return depth,plans


def provisional(x,y,mode,order,depth,width,seed):
    order=np.ascontiguousarray(order,'u1')
    if not (x.shape==(len(y),8) and x.dtype==y.dtype==np.uint8
            and x.flags.c_contiguous and y.flags.c_contiguous and 2<=len(x)<=32
            and x.max()<96 and 0<=depth<=24 and 1<=width<=65536 and mode in (2,3)
            and order.shape==(24,) and sorted(order.tolist())==list(range(24))):
        raise ValueError('filter dimensions')
    v=np.zeros((width,25),'u1')
    weights=np.empty(width,'f8')
    losses=np.empty(width,'i4')
    cost=np.zeros(len(COST_KEYS),'u8')
    k=native().filter(mode,len(x),x.ctypes.data,y.ctypes.data,order.ctypes.data,
                      depth,width,seed,v.ctypes.data,weights.ctypes.data,losses.ctypes.data,
                      cost.ctypes.data)
    log=dict(mode=mode,width=width,seed=seed,depth=depth,order=order.tolist(),
             **dict(zip(COST_KEYS,cost.tolist())))
    return v[:k],weights[:k],losses[:k],log


def controls():
    a=np.zeros((24,25),'u1')
    a[1:,0]=1
    a[:,1]=np.arange(24)
    return a


def bounds(x,y):
    # Merging routes weakly decreases each count. Relax the group size.
    n=len(x)
    age=np.cumsum(x%4+1,axis=1)
    keys=x//4
    lower=np.zeros((2,n),int)
    upper=np.zeros_like(lower)
    r=np.arange(n)
    for h in range(2):
        solo=np.zeros((n,24),int)
        merged=np.zeros(n,int)
        for pos in range(8):
            d=age[:,pos]
            idx=keys[:,pos]
            a=d>merged
            b=d>solo[r,idx]
            lower[h]+=a
            upper[h]+=b
            merged=np.where(a|bool(h),d+3,merged)
            solo[r,idx]=np.where(b|bool(h),d+3,solo[r,idx])
    return ((y<lower)|(y>upper)).sum(1)


def bank(x,y,acquire=False,width=WIDTH):
    v=controls()
    loss=(fares(v,x)!=y).sum(1)
    wt=np.log(np.r_[.4,np.full(23,.2/23)])-loss*LN72
    lb=bounds(x,y)
    max_dynamic=.2*np.exp(-lb*LN72).sum()
    risk=max_dynamic/(max_dynamic+np.exp(wt).sum())
    log=dict(control_errors=loss.tolist(),control_ticks=8*len(x)*24,
             bound_ticks=8*len(x)*4,forced_at_least=lb.tolist(),
             structural_upper=float(risk),runs=[],skip=bool(risk<1e-5))
    vs,ws,ls=[v],[wt],[loss]
    if not log['skip']:
        depth,plans=orderings(x,acquire)
        for j,order in enumerate(plans):
            for mode in (2,3):
                a,b,c,w=provisional(x,y,mode,order,depth,width,28101+2*j+mode+10*len(x))
                vs.append(a)
                ws.append(b+math.log(.2/len(plans)))
                ls.append(c)
                log['runs'].append(w)
    v,w,loss=np.vstack(vs),np.concatenate(ws),np.concatenate(ls)
    norm=np.exp(w-w.max())
    norm/=norm.sum()
    log.update(mass=np.bincount(v[:,0],norm,minlength=4).tolist(),
               ess=float(1/(norm@norm)),states=len(w),best=int(loss.min()),
               support_complete=bool(not log['skip'] and all(
                   not r['dropped'] and r['depth']>=23 for r in log['runs'])))
    return v,norm,loss,log


def sample(v,prob,n,seed):
    rng=np.random.default_rng(seed)
    u=(np.arange(n)+rng.random(n))/n
    cdf=prob.cumsum()
    idx=np.searchsorted(cdf,u*cdf[-1],side='right')
    return np.ascontiguousarray(v[idx])


def goals(seed=41133,rows=128):
    rng=np.random.default_rng(seed)
    iid=4*rng.integers(24,size=(rows,12))+rng.integers(4,size=(rows,12))
    route=rng.integers(24,size=(rows,16))
    stay=rng.random((rows,16))<.4
    for i in range(1,16):
        route[:,i]=np.where(stay[:,i],route[:,i-1],route[:,i])
    return (iid,4*route+rng.integers(3,size=route.shape))


def neighbors(a):
    v=controls()
    if a[0]<2:
        return v
    i,j=np.where(np.triu(a[1:,None]!=a[None,1:]))
    cand=np.tile(a,(len(i)+1,1))
    q=np.arange(len(i))
    cand[q,1+i]=a[1+j]
    cand[q,1+j]=a[1+i]
    cand[-1,0]=5-a[0]
    return np.vstack([v,cand])


def project(v,p,loss,data):
    modes=np.bincount(v[:,0],p,minlength=4)
    idx=np.where(v[:,0]==modes.argmax())[0]
    top=idx[loss[idx].argmin()]
    peak=v[top]
    data.update(peak=spec(peak),peak_errors=int(loss[top]),steps=[],samples=0,decision_ticks=0)
    if p.max()>.99999:
        data.update(medoid=spec(v[p.argmax()]),peak_probability=float(p.max()))
        return v[p.argmax()]
    trials=goals()
    pts=sample(v,p,DRAW,41134)
    cand,counts=np.unique(pts,axis=0,return_counts=True)
    data.update(samples=DRAW,empirical_states=len(cand),draw_sha=sha(pts.tobytes()),
                validation_sha=sha([q.tolist()for q in trials]))
    def raw(models):
        data['decision_ticks']+=len(models)*sum(x.size for x in trials)
        return np.hstack([fares(models,x)for x in trials]).astype('i4')
    z=raw(cand)
    pos=np.arange(z.shape[1])*17
    dist=np.bincount((z+pos).ravel(),np.repeat(counts,len(pos)),
                     minlength=17*len(pos)).reshape(-1,17)
    penalty=np.minimum(abs(np.subtract.outer(np.arange(17),np.arange(17))),4)
    fee=dist@penalty
    def choice(y):
        return fee[np.arange(len(pos)),y].sum(1)
    score=choice(z)
    best=score.argmin()
    init=cand[best]
    data['medoid']=spec(init)
    data['medoid_risk']=int(score[best])
    data['risk_denominator']=4*DRAW*len(pos)
    winner,value=init,score[best]
    for start in [init,peak]:
        model=start
        current=choice(raw(model[None]))[0]
        trace=[]
        for _ in range(6):
            candidates=neighbors(model)
            score=choice(raw(candidates))
            best=score.argmin()
            trace.append([len(candidates),int(current),int(best),int(score[best])])
            if score[best]>=current:
                break
            current,model=score[best],candidates[best]
        data['steps'].append(trace)
        if current<value:
            winner,value=model,current
    data['projected_risk']=int(value)
    return winner


def solve(x,y):
    if len(x)not in (16,32):
        raise ValueError('expected 16 or 32 requests')
    a,b=checked(x,y)
    v,p,loss,stats=bank(a,b)
    winner=project(v,p,loss,stats)
    stats.update(input=sha([x,y]),method=METHOD,
                 errors=int((fares(winner[None],a)[0]!=b).sum()),final_ticks=a.size)
    return spec(winner),stats

# Word motifs include a random block, weighted comparisons, and
# simultaneous coverage of several different testable relationships.
MOTIFS=np.array([
 [0,1,2,3,4,5,6,7],
 [0,1,2,3,4,5,0,1],
 [0,1,2,3,4,5,0,2],
 [0,1,0,1,2,3,4,5],
 [0,1,0,1,0,1,2,3],
 [0,1,0,1,0,2,3,4],
 [0,1,0,1,2,3,2,4],
 [0,1,2,0,1,2,3,4],
 [0,1,2,0,1,2,0,3],
 [0,1,2,0,1,0,2,3],
 [0,1,2,3,0,1,3,4],
 [0,1,2,3,0,2,1,4],
 [0,1,2,3,0,1,2,4],
 [0,1,2,3,0,1,2,0],
 [0,1,2,3,2,4,0,1],
 [0,1,2,3,0,1,0,2],
 [0,1,2,3,0,1,0,1],
 [0,1,2,3,0,2,2,3],
 [0,1,2,0,1,3,0,1],
 [0,1,2,0,1,2,0,1],
 [0,1,2,0,1,2,3,0],
 [0,1,2,3,0,2,1,3],
 [0,1,0,1,2,0,3,4],
 [0,1,2,3,1,4,0,1],
 [0,1,2,3,4,5,6,7],
 [0,1,2,3,4,5,6,7],
 [0,1,2,3,4,5,6,7],
],dtype=int)
TEMPOS=np.array([
 [3,0,0,0,3,0,0,0],
 [3,0,0,3,0,0,3,0],
 [3,1,1,1,1,1,1,1],
 [3,0,0,0,0,0,0,0],
 [3,0,1,1,0,1,1,0],
 [3,0,3,0,3,0,3,0],
 [3,1,1,1,1,3,0,0],
 [3,2,2,2,2,2,2,2],
],dtype=int)


def menu(n,seed,count=1200):
    rng=np.random.default_rng(seed)
    labels=2*n-1 if n<=12 else 23+n-12
    labels=min(labels,24)
    new=2 if n<=12 else int(n<=13)
    key=rng.random((count,labels))
    key[:,:new]-=2
    order=np.argsort(key,axis=1)
    order=(order+labels-new)%labels
    pattern=MOTIFS[rng.integers(len(MOTIFS),size=count)]
    routes=np.take_along_axis(order,pattern%labels,1)
    speed=TEMPOS[rng.integers(len(TEMPOS),size=count)]
    speed[count//2:]=rng.choice(4,size=(count-count//2,8),p=[.47,.25,.14,.14])
    # First pair always interacts. Keep a broad selection of control tests.
    speed[:,1]%=3
    routes[-128:]=np.argsort(rng.random((128,24)),axis=1)[:,:8]
    speed[-128:]=rng.integers(3,size=(128,8))
    return np.asarray(4*routes+speed,dtype='u1')


def acquire(x,y):
    n=len(x)
    if n<2:
        return OPEN[n][:],dict(forecast=0 if n==0 else (8 if y[0]>=0 else -8),candidates=1)
    a,b=checked(x,y)
    v,p,loss,stats=bank(a,b,True,4096)
    if n==2:
        words=np.array([[1]*6+[7,8]],'u1')
    else:
        words=menu(n,81341+n)
    probe=sample(v,p,768,34108+n)
    z=fares(probe,words).astype('i4')
    hist=np.bincount((z+9*np.arange(len(words),dtype='i4')).ravel(),
                     minlength=9*len(words)).reshape(-1,9)
    py=.0125+.8875*hist/len(probe)
    ent=-(py*np.log2(py)).sum(1)
    if n<16 and len(words)>128 and sum(stats['mass'][2:])>.75:
        ent[-128:]-=.5
    t=int(ent.argmax())
    sign=-1 if min(y)<0 else 1
    bill=np.sum([list(q[k]for k in COST_KEYS)for q in stats['runs']],axis=0).tolist()
    ev=dict(forecast=sign*int(py[t].argmax()),law=stats['mass'],candidates=len(words),
            generation=sha(words.tobytes()),selected=t,skipped=stats['skip'],
            control_ticks=stats['control_ticks'],bounds=stats['bound_ticks'],
            sample=sha(probe.tobytes()),observed_p=py[t].tolist(),histograms=sha(hist.tobytes()),
            ticks=z.size*8,search=bill if stats['runs'] else [0]*len(COST_KEYS))
    return words[t].tolist(),ev


def buyer(ask):
    x,y,events=[],[],[]
    for n in range(32):
        word,event=acquire(x,y)
        events.append(dict(event,n=n,before=sha([x,y,word])))
        reply=ask(word)
        if type(reply)is not int or abs(reply)>8:
            raise ValueError('meter')
        x.append(word)
        y.append(reply)
    return dict(x=x,y=y,events=events,work=dict(method=METHOD,columns=list(COST_KEYS),
                candidates=sum(q['candidates']for q in events),search=np.sum(
                    [q['search']for q in events if 'search'in q],axis=0).tolist(),
                ticks=sum(q.get('ticks',0)+q.get('control_ticks',0)+q.get('bounds',0)
                          for q in events)))
