"""Finite diagnostic with complete point-template and color support."""
from fractions import Fraction
from collections import defaultdict
from itertools import combinations
from math import comb
import hashlib,json,time,resource
import numpy as np
if __package__:
    from .geometry import Q,DIST
else:
    from geometry import Q,DIST

SITES=(4,21,26,46,82,104,125,195,212,217,238)
MASKS=np.array([[int(j in on)for j in range(8)]for on in combinations(range(1,8),4)],dtype='i1')
OPEN=[[0]*4,[1,16,17,0]]
SEED=67198423


def layouts(sites=SITES,n=7):
    """Exact unordered law induced by sequential uniform legal choices."""
    old={():Fraction(1)}
    for _ in range(n):
        cur=defaultdict(Fraction)
        for accepted,p in old.items():
            free=[q for q in sites if DIST[0,q]>=16 and all(DIST[j,q]>=9 for j in accepted)]
            assert free
            for q in free:
                cur[tuple(sorted((*accepted,q)))]+=p/len(free)
        assert sum(cur.values())==1
        old=cur
    return dict(sorted(cur.items()))


def bank():
    ordered=layouts()
    h=np.asarray([[0,*k] for k in ordered])
    law=np.asarray([float(v) for v in ordered.values()])
    # Threshold 8 includes the two equally weighted literal controls.
    prior=np.r_[[.4 if i==8 else .025 for i in range(4,13)],np.tile(np.repeat(law*.2/35,35),2)]
    assert abs(prior.sum()-1)<1.e-12
    rank=DIST[h]*256+h[:,:,None]
    first=rank.argmin(axis=1)
    retains=rank-rank.min(axis=1,keepdims=True)<=16*256
    transitions=np.where(retains,np.arange(8)[None,:,None],first[:,None,:])
    return h,prior,first,transitions


def features(model,x):
    h,_,first,transition=model
    x=np.asarray(x)
    start=np.zeros((len(h),len(x)),int)
    visits=[]
    for tick in x.T:
        start=transition[np.arange(len(h))[:,None],start,tick[None,:]]
        visits.append(start)
    f=[((x.ravel()%16)>=np.arange(4,13)[:,None]).astype('i1')]
    for which in (first[:,x.ravel()],np.stack(visits,axis=-1).reshape(len(h),-1)):
        labels=MASKS[:,which].transpose(1,0,2)
        f.append(labels.reshape(35*len(h),-1))
    return 2*np.vstack(f)-1


def paths(key,n):
    r=np.random.default_rng([SEED,key])
    jumps=r.integers(256,size=(n,12))
    point=r.integers(16,size=(n,2))
    walk=[point]
    for inc in r.integers(-3,4,size=(11,n,2)):
        point=np.clip(point+inc,0,15)
        walk.append(point)
    return np.vstack((jumps,np.stack(walk,axis=1)@np.array([1,16])))


def design(local):
    r=np.random.default_rng([SEED,1+int(local)])
    order=list(OPEN)
    if local:
        for _ in range(30):
            pts=[r.integers(16,size=2)]
            for i in range(3):
                pts.append(np.clip(pts[-1]+r.integers(-3,4,size=2),0,15))
            order.append((np.asarray(pts)@np.array([1,16])).tolist())
    else:
        q=r.permutation(256)[:120]
        order.extend(q.reshape(30,4).tolist())
    assert len(order)==32
    return order


def posterior(prior,x,y):
    length=x.shape[1]
    # Dot product counts agreements minus disagreements. Include both display signs.
    dots=y.astype(float)@x.T
    errors=((length-dots)/2).astype(int)
    log=np.log(prior)[None,:]-.5*length*np.log(19.)
    v=np.stack([log+.5*dots*np.log(19.),log-.5*dots*np.log(19.)],axis=1)
    w=np.exp(v-v.max(axis=(1,2),keepdims=True))
    w/=w.sum(axis=(1,2),keepdims=True)
    assert np.allclose(w.sum(axis=(1,2)),1)
    return w,errors


def project(w,errors,panel,n):
    """Optimal posterior agreement for one feasible template and its paid sign."""
    delta=w[:,0]-w[:,1]
    mean=delta@panel
    unconstrained=(1+np.abs(mean).mean(1))/2
    life=mean@panel.T/panel.shape[1]
    signed=np.where(2*errors<=n,life,-life)
    top=signed.max(1)
    choice=(signed>=(top[:,None]-2.e-13)).argmax(1)
    attained=.5+.5*signed[np.arange(len(choice)),choice]
    assert np.all(attained<=unconstrained+1.e-12)
    return choice,attained,unconstrained


def new_sign(n=64):
    """Expected sign after n more paid labels. Row = current errors. Column = true tail errors."""
    answer=np.empty((n+1,n+1))
    for errors in range(n+1):
        p=np.array([1.])
        for i in range(n):
            flip=.95 if i<errors else .05
            p=np.convolve(p,[1-flip,flip])
        answer[:,errors]=2*np.cumsum(p)[::-1]-1
    return answer


def frozen_risk(w,errors,key,tail,panel):
    rows=np.arange(len(key))
    d=errors[rows,key]
    d2=np.rint((tail.shape[1]-tail[key].astype(float)@tail.T)/2).astype(int)
    orientation=new_sign(tail.shape[1])
    signed=w[:,0]*orientation[d[:,None],d2]-w[:,1]*orientation[d[:,None],tail.shape[1]-d2]
    raw=panel[key]@panel.T/panel.shape[1]
    return .5+.5*(signed*raw).sum(1)


def trial(model,orders,targets,truth,sign,mistake,held):
    t=features(model,orders)
    y=t[truth]*sign[:,None]*mistake
    record={}
    marks={}
    for n in (64,128):
        w,d=posterior(model[1],t[:,:n],y[:,:n])
        picks,optimal,upper=project(w,d,targets,n)
        marks[str(n)]=picks.tolist()
        if n==64:
            saved=picks
            record['expected_frozen32']=frozen_risk(w,d,picks,t[:,64:],targets)
        for name,selected in ([('early',picks)]if n==64 else [('cold',picks),('frozen',saved)]):
            if name!='frozen':
                record[name+'_optimal']=optimal
                record[name+'_unrestricted']=upper
                record[name+'_max_atom']=w.max((1,2))
            s=np.where(2*d[np.arange(len(y)),selected]<=n,1,-1)
            z=targets[selected]*s[:,None]
            ref=targets[truth]*sign[:,None]
            record[name+'_actual']=(z==ref).mean(1)
            grade=held[selected]*s[:,None]==held[truth]*sign[:,None]
            record[name+'_fresh']=grade.mean(1)
            record[name+'_fresh_jumps']=grade[:,:1536].mean(1)
            record[name+'_fresh_walks']=grade[:,1536:].mean(1)
            record[name+'_exact_spec']=((selected==truth)&(s==sign)).astype(float)
    summary={}
    for label,subset in [('all',slice(None)),('controls',truth<9),
                         ('nearest',(truth>=9)&(truth<9+35*len(model[0]))),
                         ('capture',truth>=9+35*len(model[0]))]:
        rows=len(truth[subset])
        summary[label]=dict(rows=rows,**{k:float(v[subset].mean())for k,v in record.items()})
    return dict(summary=summary,choices=hashlib.sha256(json.dumps(marks).encode()).hexdigest())


def run():
    tic=time.process_time()
    model=bank()
    r=np.random.default_rng([SEED,9])
    truth=r.choice(len(model[1]),size=240,p=model[1])
    sign=r.choice([-1,1],size=len(truth))
    mistake=np.where(r.random((len(truth),128))<.05,-1,1)
    targets=np.ascontiguousarray(features(model,paths(5,128)),dtype='f8')
    out=dict(layouts=len(model[0]),oriented=2*len(model[1]),masses=sorted(set(map(str,layouts().values()))))
    held=features(model,paths(99,128))
    for is_local in (False,True):
        out['local' if is_local else 'jumps']=trial(model,design(is_local),targets,truth,sign,mistake,held)
    out.update(peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,seconds=time.process_time()-tic)
    return out


if __name__=='__main__':
    print(json.dumps(run(),indent=1,sort_keys=True))
