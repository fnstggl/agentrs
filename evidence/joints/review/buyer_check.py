"""Audit challenge acquisition in joint-mask space using the Hamming Gram."""
from collections import Counter
from itertools import product
import ctypes as ct
import sys
import numpy as np
from aliases.review.reference import check,canonical,sha
if __package__:
    from . import global_check as v
else:
    import global_check as v


def menu():
    pool=[[],[0,1],[2,3],[3,4]]
    options=[8+16*k+d for k in range(5) for d in (1,4)]
    for left,right in product((0,1),(2,3)):
        for code in range(1,1<<10):
            if code.bit_count()<=4:
                pool.append([left,right]+[u for i,u in enumerate(options) if code>>i&1])
    r=np.random.default_rng(52010419)
    for i in range(16000):
        count=i%3
        w=[i//6%2,2+i//3%2][:count]
        n=int(r.integers(max(3,count+2),7))
        if i%24<12:
            path=[0]+([3] if n-count>=4 else [])+[2,1]+([0] if count<2 else [])
            for a,b in zip(path,path[1:]):
                if len(w)==n:
                    break
                rev=r.integers(2)
                slot=4*b+a if rev else 4*a+b
                w.append(8+16*int(r.integers(5))+slot)
        while len(w)<n:
            a,b,k=[int(r.integers(l)) for l in (4,3,5)]
            w.append(8+16*k+4*a+b+int(b>=a))
        pool.append(w)
    z=v.render(v.pack(pool))
    keep={}
    for i,signature in enumerate(np.packbits(z,axis=1)):
        keep.setdefault(signature.tobytes(),i)
    idx=list(keep.values())[:3072]
    words=[pool[t] for t in idx]
    return words,z[idx].astype(float),dict(bank_draws=len(pool),bank_size=len(idx),
            bank_truth_tests=len(pool)*v.N,bank_unique=len(keep),bank_sha256=sha(v.pack(words).tobytes()))


def kernel():
    x=v.scenarios()
    z=v.render(x)
    packed=np.ascontiguousarray(np.packbits(z.T,axis=1)).view(np.uint64)
    delta=np.zeros((v.N,v.N),np.int32)
    distance=v.library().hamming_global
    distance.argtypes=[ct.c_int]*2+[ct.c_void_p]*2
    distance.restype=None
    distance(v.N,packed.shape[1],packed.ctypes.data,delta.ctypes.data)
    sizes=z.sum(0,dtype='i4')
    second=(sizes[:,None]+sizes-delta)/(2*v.G)
    avg=sizes/v.G
    k=second-np.outer(avg,avg)
    eig,U=np.linalg.eigh(k)
    check(eig[0]>-2.e-12 and abs(eig[-97]-v.setup('tapes-challenge')['tail'])<1.e-12,'spectrum')
    top=eig[-96:]
    V=U[:,-96:].copy()
    residual=k-(V*top)@V.T
    return avg,second,k,top,V,residual,eig[-97]


def commitment(*parts):
    def columns(x):
        return np.rint(x*1.e13) if x.dtype.kind=='f' else x
    return sha(b''.join(columns(x).astype('<i8').tobytes() for x in parts))


def order(z):
    return np.argsort(-np.rint(z*1.e13),kind='stable')


def rounded_prior(z,y):
    # Use the original product order only for digitized commitments.
    b=sum(y)
    u,w=v.RATES.T
    m=z.sum(0,dtype='i4')[:,None]
    r=(np.array(y,'i4')@z)[:,None]
    t=u**(b-r)*(1-u)**(len(y)-m-b+r)*w**r*(1-w)**(m-r)
    p=t*v.PRIOR[:,None]
    p/=p.sum()
    check(np.max(abs(p-v.priors(z,y)))<1.e-13,'ordered masses')
    return p


def projected(A,weights,K,opening=-1):
    # Shared floating-point evaluation order on the independently computed
    # Hamming kernel. This part reproduces the lossy 13-digit array hash.
    mean,_,kernel,eigen,U,resid,rho=K
    p0,p1=v.RATES.T
    gap=p1-p0
    base=float((weights@p0).sum())
    change=weights@gap
    pred=base+A@change
    if opening>=0:
        return dict(id=opening,p=pred[0],gain=None,short=[opening],
                    commitment=commitment(pred,np.array([opening])))
    cross=weights@(gap*p0)
    energy=weights@(gap*gap)
    B=A*energy
    B+=cross
    B-=pred[:,None]*change
    shift=float((weights@(p0*p0)).sum())+A@cross-base*pred+B@mean
    var=pred*(1-pred)
    approx=B@U
    floor=(shift**2+(approx*approx)@eigen)/var
    norm=lambda x:np.einsum('ij,ij->i',x,x)
    size=norm(B)
    upper=floor+rho*np.maximum(0,size-norm(approx))/var
    active=order(energy)[:128]
    X=np.ascontiguousarray(B[:,active])
    Y=X@resid[np.ix_(active,active)]
    tail=np.sqrt(np.maximum(0,np.einsum('ij,ij->i',Y,X))/var)
    allowance=np.sqrt(np.maximum(0,size-norm(X))*rho/var)
    middle=floor+tail**2
    upper=np.minimum(upper,floor+(tail+allowance)**2)
    lower=floor+np.maximum(0,tail-allowance)**2
    ranked=order(np.clip(middle,lower,upper))
    contenders=ranked[upper[ranked]>=lower.max()-1.e-12]
    keep=contenders[:128]
    small=B[keep]
    gain=(shift[keep]**2+np.einsum('ij,ij->i',small@kernel,small))/var[keep]
    idx=order(gain)[0]
    rest=upper.copy()
    rest[keep]=gain
    item=keep[idx]
    return dict(id=int(item),p=float(pred[item]),gain=float(gain[idx]),short=keep.tolist(),
                gap=max(0.,float(rest.max()-gain[idx])),contenders=len(contenders),
                unresolved=len(contenders)-len(keep),active_commit=commitment(active),
                commitment=commitment(pred,middle,lower,upper,keep,gain),
                aux=(pred,lower,upper,gain))


def independent(A,weights,K):
    # For each query multiply future predictions by the query likelihood
    # and subtract marginal probability times predictive mean. Use the
    # *uncentered* second moment and include a separate intercept explicitly.
    mean,gram=K[:2]
    u,b=v.RATES.T
    r0=weights@u
    r1=weights@b
    p=(1-A)@r0+A@r1
    c=(1-A)@(weights@(u*u))+A@(weights@(u*b))-p*r0.sum()
    d=(1-A)*(weights@(u*(b-u)))+A*(weights@(b*(b-u)))-p[:,None]*(r1-r0)
    val=c*c+2*c*(d@mean)+np.sum((d@gram)*d,axis=1)
    return p,val/(p*(1.-p))


def independent_contender(p,q,x):
    # Expected loss for fixed candidate under its own two-bin refit.
    mean,gram=x[:2]
    a,b=v.RATES.T
    target=q@(b-a)
    base=(q@a).sum()
    scalar=(q@(a*a)).sum()+(q@(b*b-a*a))@mean
    total=base+target@mean
    hit=base*mean+gram@target
    u,v0=p.T
    return scalar+mean*v0**2+(1-mean)*u**2-2*(v0*hit+u*(total-hit))


def extra_prior(K):
    tapes=v.load('tapes-challenge')
    records=v.load('fit-challenge')
    close=[]
    peak=0.
    for t,r in zip(tapes,records,strict=True):
        x,y=v.paid_history(t)
        responses=v.render(v.pack(x))
        for n in (16,32):
            trial=r['arms']['challenge'][str(n)]
            choice=trial['info']['prior']
            z=responses[:n]
            head=v.calibrated(z,y[:n])
            q=v.priors(z,y[:n])
            costs=independent_contender(head,q,K)
            i=v.IDS.tolist().index(choice['id'])
            tied=np.flatnonzero(costs<=min(costs)+1.e-12)
            check(i in tied,'restricted optimum')
            if len(tied)>1:
                alternatives=v.IDS[tied].tolist()
                close.append([t['g'],t['k'],n,choice['id'],alternatives,
                              float(costs[i]-costs.min())])
            peak=max(peak,float(abs(costs[i]-choice['loss'])))
    return dict(potential_ties=close,peak=peak)


def inspect(buyer='challenge'):
    data=v.load('tapes-'+buyer)
    K=kernel()
    menu_words,A,work=menu()
    setup=v.setup('tapes-'+buyer)
    check(all(setup[k]==val for k,val in work.items()),'menu setup')
    independent_prior=extra_prior(K)
    cache={}
    stats=Counter()
    maxerr=maxbound=0.
    bound_cases=[]
    mismatches=[]
    for case,t in enumerate(data):
        x,y=v.paid_history(t)
        paid=v.render(v.pack(x))
        stats.update(calls=32,within=int(t['within']),actions=t['bill']['32']['actions'])
        for i,event in enumerate(t['data']['events']):
            key=tuple(sorted(zip((tuple(t) for t in x[:i]),y[:i])))
            q=rounded_prior(paid[:i],y[:i])
            v.check_posterior(event,q,i)
            if key not in cache:
                direct=i>=2 and (bool(event['unresolved']) or
                                 (case<5 and i in (2,7,15,31)))
                result=projected(A[i:i+1] if i<2 else A,q,K,i if i<2 else -1)
                if i>=2:
                    pred,low,hi,fine=result.pop('aux')
                    ids=result['short']
                    p,raw=independent(A if direct else A[ids],v.priors(paid[:i],y[:i]),K)
                    actual=raw[ids] if direct else raw
                    probabilities=p[ids] if direct else p
                    delta=max(abs(actual-fine).max(),abs(pred[ids]-probabilities).max())
                    maxerr=max(maxerr,float(delta))
                    check(maxerr<2.e-12,'direct utility')
                    check(actual.max()-actual[ids.index(result['id'])]<2.e-13,'shortlist tie')
                    stats.update(direct_scores=len(raw),direct_forecasts=len(p))
                    if direct:
                        maxbound=max(maxbound,float(max((low-raw).max(),(raw-hi).max())))
                        check(maxbound<1.e-12,'bound containment')
                        miss=float(raw.max()-raw[result['id']])
                        check(miss<result['gap']+1.e-12,'bound gap')
                        stats.update(entire_menus=1)
                        if result['unresolved']:
                            bound_cases.append(dict(group=t['g'],law=t['k'],at=i+1,
                                     skipped=result['unresolved'],logged_gap=result['gap'],
                                     actual_gap=miss,selected=result['id'],full_id=int(raw.argmax())))
                cache[key]=result
            r=cache[key]
            check(x[i]==menu_words[r['id']] and event['id']==r['id'] and
                  event['short']==r['short'],'decision')
            check(abs(event['p']-r['p'])<1.e-13 and
                  (event['gain'] is None if i<2 else abs(r['gain']-event['gain'])<1.e-13),
                  'prior forecasts and gains')
            if i>=2:
                check(event['active']==128 and event['active_commit']==r['active_commit'] and
                      event['contenders']==r['contenders'] and event['unresolved']==r['unresolved']
                      and abs(event['gap']-r['gap'])<1.e-12,'shortlist')
            if event['commitment']!=r['commitment']:
                mismatches.append([case,i])
            broad=3072 if i>=2 else 0
            count=len(r['short']) if i>=2 else 0
            target=dict(evaluated=broad or 1,coarse=broad,coarse_rank=96 if broad else 0,
                        refined=count,kernel_goals=v.G if count else 0,
                        products=broad*(v.N*96+128*128)+count*v.N*v.N,repeat=x[:i].count(x[i]))
            check(all(event[k]==q for k,q in target.items()),'buyer meter')
            stats.update(choices=1,coarse=broad,refined=count,products=target['products'],
                         repeats=int(target['repeat']>0),incomplete=int(event.get('unresolved',0)>0))
        if case%10==9:
            print('buyer cases',case+1,'distinct histories',len(cache),'commit mismatches',len(mismatches),
                  file=sys.stderr,flush=True)
    return dict(tapes=sha(data),menu=work,checks=stats,max_bound_violation=maxbound,
                unresolved=bound_cases,independent_risk_error=maxerr,
                restricted=independent_prior,distinct_prefixes=len(cache),hash_mismatches=mismatches)


if __name__=='__main__':
    print(canonical(inspect()).decode())
