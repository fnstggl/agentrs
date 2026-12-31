"""Conventional inversion of a two-pulse network from endpoint observations."""
import ctypes as ct
from hashlib import sha256
from itertools import combinations
import json
import math
import os
import numpy as np

P=ct.c_void_p
I=ct.c_int
M=4095
D=tuple(range(12))
TRIPLES=np.array(list(combinations(D,3)),np.uint8)
ACCESS=np.all(TRIPLES[None]!=np.arange(12)[:,None,None],2)
CAP=2048
LIMIT=5000000
DETAILS=('complete','nodes','attempts','dismissed_old','found','local_paths','restarts',
         'restarted_leaves','charged_attempts','charged_nodes','charged_dismissed','retained')


def _digest(obj):
    if not isinstance(obj,bytes):
        obj=json.dumps(obj,sort_keys=True,separators=(',',':')).encode()
    return sha256(obj).hexdigest()


def _lib():
    lib=ct.CDLL(os.environ.get('QUORUM_RIVAL_LIB','work/.cache/quorum/rival.so'))
    for fn,args in ((lib.collect,[I,P,P,I,I,I,P,P]),(lib.local,[I,P,P,I,P,P]),
                    (lib.longer,[I,P,P])):
        fn.argtypes=args
        fn.restype=I if fn==lib.collect else None
    return lib


def _prefix(x,y):
    if not (len(x)==len(y) and 2<=len(x)<=32 and x[:2]==[0,M] and
            all(type(a) is int and 0<=a<=M for a in x+y) and y[0] in (0,M) and y[1]==M-y[0]):
        raise ValueError('invalid prefix')
    return np.array(x,'u2'),np.array(y,'u2')^np.uint16(y[0])


def _signatures(masks):
    bits=((np.asarray(masks)[None]>>np.arange(12)[:,None])&1).astype('u1')
    a,b,c=bits[TRIPLES.T]
    return np.vstack(((a&b)|((a|b)&c),bits))


def _once(X,Y):
    z=_signatures(X)
    need=(Y[None]>>np.arange(12)[:,None])&1
    live=ACCESS&np.all(z[None,:220]==need[:,None],axis=-1)
    return [np.flatnonzero(row) for row in live]


def _spec(row):
    return [int(row[0]),row[1:].reshape((12,3)).tolist() if row[0] else []]


def _infer(lib,X,Y,limit,cap,diverse=False):
    if diverse and cap<1536:
        raise ValueError('restart capacity')
    n=len(Y)
    labels=_once(X,Y)
    once=math.prod(len(t) for t in labels)
    hold=int(np.array_equal(X,Y))
    pieces=[]
    represented=[]
    if hold:
        pieces.append(np.zeros((1,37),'u1'))
        represented.append(1)
    if once:
        amount=min(once,cap)
        models=np.ones((amount,37),'u1')
        rng=np.random.default_rng([619721,n])
        rank=np.arange(amount)
        for j,q in enumerate(labels):
            pick=q[rank%len(q)] if once<=cap else rng.choice(q,size=cap)
            models[:,1+3*j:4+3*j]=TRIPLES[pick]
            rank//=len(q)
        pieces.append(models)
        represented.append(once)
    work=np.zeros((2,len(DETAILS)),'u8')
    out=np.empty((2*cap,37),'u1')
    if lib.collect(n,X.ctypes.data,Y.ctypes.data,limit,cap,int(diverse),out.ctypes.data,work.ctypes.data):
        raise ValueError('leaf outside support')
    z=0
    searches=[]
    for arr in work.tolist():
        detail=dict(zip(DETAILS,arr))
        if not detail['restarts']:
            for k in ('nodes','attempts','dismissed_old'):
                detail['charged_'+k]=detail[k]
        searches.append(detail)
        if detail['retained']:
            pieces.append(out[z:z+detail['retained']])
            z+=detail['retained']
            represented.append(max(detail['found'],detail['retained']))
    modes=[True,True,*map(bool,work[:,0])]
    counts=[hold,once,*work[:,4].tolist()]
    log=dict(visible=n,once_tests=12*165,once_sizes=list(map(len,labels)),limits=[limit,cap],
             by_mode_complete=modes,counts=counts,counts_complete=all(modes),
             complete=all(modes) and once<=cap,searches=searches,
             attempts=sum(s['charged_attempts'] for s in searches),
             nodes=sum(s['charged_nodes'] for s in searches))
    if not pieces:
        return None,None,log
    # Use one unit of mass per Lag assignment. Relay and Once each have
    # three times fewer options per site. Literal cases fix the display.
    ratio=(2*495**12,3**12,3**12,1)
    weights=np.concatenate([np.full(len(a),ratio[a[0,0]]*count/len(a))
                            for a,count in zip(pieces,represented,strict=True)])
    models=np.vstack(pieces)
    log.update(retained=len(models),bank=_digest(models.tobytes()))
    return models,weights,log


def _predict(lib,models):
    a=np.ascontiguousarray(models,'u1')
    z=np.zeros((len(a),3,12,32),'<u8')
    lib.longer(len(a),a.ctypes.data,z.ctypes.data)
    return z


def _unpack(pred):
    return np.unpackbits(pred.view(np.uint8),axis=-1,bitorder='little')


def _agree(pred,weights):
    # Agreement with the empirical conditional bit law over all initial
    # masks. Complement twins give the other half with the same losses.
    p=pred[:,1:]
    n=len(p)
    votes=np.zeros((2,12,2048),'f8')
    for i in range(0,n,64):
        votes+=np.einsum('b,bdik->dik',weights[i:i+64],_unpack(p[i:i+64]))
    total=weights.sum()
    diff=2*votes-total
    scores=np.empty(n,'f8')
    for i in range(0,n,64):
        scores[i:i+64]=np.einsum('bdik,dik->b',_unpack(p[i:i+64]),diff)
    scores+=np.sum(total-votes)
    denom=total*votes.size
    return scores/denom,np.maximum(votes,total-votes).sum()/denom


def _paid(pred,X,Y):
    q=np.where(X<2048,X,M-X)
    raw=_unpack(pred[:,0])[:,:,q]
    needed=(np.where(X<2048,Y,M-Y)[None]>>np.arange(12)[:,None])&1
    return np.count_nonzero(raw!=needed[None],axis=(1,2))


def census(x,y):
    """List every compatible graph exactly once when complete, else None."""
    X,Y=_prefix(x,y)
    models,_,info=_infer(_lib(),X,Y,LIMIT,CAP)
    if not info['complete']:
        return None,info
    return (list(map(_spec,models)) if models is not None else []),info


def solve(x,y):
    if len(x) not in (16,32):
        raise ValueError('deadline')
    X,Y=_prefix(x,y)
    lib=_lib()
    models,weights,w=_infer(lib,X,Y,LIMIT,CAP,True)
    w['inverted']=bool(y[0])
    w['fallback']=[]
    if models is None:
        w['complete']=False
        # Keep the original failure visible. Find proposals on nested
        # shortened prefixes, then charge and minimize full-prefix error.
        for n in (len(x)-2,len(x)//2,2):
            models,weights,r=_infer(lib,X[:n],Y[:n],180000,384)
            w['fallback'].append(r)
            if models is not None: break
    pred=_predict(lib,models)
    errors=_paid(pred,X,Y)
    if not w['fallback'] and np.any(errors):
        raise ValueError('inconsistent proposal')
    if w['fallback']:
        weights=(errors==errors.min()).astype(float)
    scores,bound=_agree(pred,weights)
    best=int(np.argmax(np.where(errors==errors.min(),scores,-1)))
    w.update(chosen=best,disagreements=int(errors[best]),
             conditional_mean=min(1.,float(scores[best])),conditional_upper=min(1.,float(bound)),
             synthetic_assignments=len(models)*2048,calibration_rows=len(models)*len(x),
             forecasts=_digest(pred.tobytes()),scores=_digest(scores.tobytes()))
    w['forecast_scope']='conditional' if w['complete'] else 'retained_only'
    return _spec(models[best]),w


def _uncertainty(prob):
    p=np.clip(prob,1e-13,1-1e-13)
    return (-p*np.log2(p)-(1-p)*np.log2(1-p)).mean(axis=0)


def _local(lib,X,Y,signals):
    """One-site relaxation, with independent ordered signature triples."""
    n=len(X)
    draws=160
    atoms=np.zeros((12,2,draws,3),'u2')
    sizes=np.zeros((12,2),'u8')
    lib.local(n,X.ctypes.data,Y.ctypes.data,draws,atoms.ctypes.data,sizes.ctypes.data)
    domains=_once(X,Y)
    # Reduce confidence since output sites share hidden rows.
    log=np.full(3,-np.inf)
    guess=np.zeros((3,12,signals.shape[1]))
    if all(len(q) for q in domains):
        log[0]=sum(math.log(len(q)/165) for q in domains)
        guess[0]=np.array([signals[q].mean(axis=0) for q in domains])
    for m,den in enumerate((220**3,11*220**2)):
        if not np.all(sizes[:,m]):
            continue
        log[m+1]=np.log(sizes[:,m]/den).sum()
        a,b,c=signals[atoms[:,m].transpose(2,0,1)]
        guess[m+1]=((a&b)|((a|b)&c)).mean(axis=1)
    if not np.isfinite(log).any():
        return signals[220:].astype(float),[0.,0.,0.]
    ratio=np.exp(.5*(log-log.max()))
    ratio/=ratio.sum()
    return np.einsum('i,ijk->jk',ratio,guess),ratio.tolist()


def _codes(signals,X):
    # Prefer distinguishing remaining pairs of similar hidden truth columns.
    f=_signatures(X)[:220].astype(float)
    distance=np.sum(f,1)[:,None]+np.sum(f,1)[None,:]-2*f@f.T
    w=.2**distance
    np.fill_diagonal(w,0)
    u=signals[:220].astype(float)*2-1
    return .5*(1-np.sum(u*(w@u),axis=0)/w.sum())


def _active_model(lib,X,Y):
    # Improve the local acquisition approximation with whole assignments.
    n=len(X)
    if n<12 or np.array_equal(X,Y):
        return None,None,{}
    budget=(n-11)*55000 if n<=15 else (310000 if n<=19 else 60000)
    models,weights,w=_infer(lib,X,Y,budget,384)
    brief=dict(census=w['complete'],leaves=w['counts'],tried=w['attempts'],nodes=w['nodes'])
    if models is None:
        return None,None,brief
    board=_unpack(_predict(lib,models)[:,0])
    brief.update(draws=len(board),bank=w['bank'])
    dist=np.einsum('m,mij->ij',weights/weights.sum(),board)
    return dist,w['complete'],brief


def buyer(ask):
    lib=_lib()
    x,y,events=[],[],[]
    tallies=dict(orders=32,moves=192,inputs=384,outputs=384,searches=0,attempts=0,nodes=0,
                 scanned=0,latent_pair_tests=0,conditional_draw_limit=0,simulated_trajectories=0)
    balanced=np.array([j for j in range(2048) if j.bit_count()==6])
    features=_signatures(balanced)
    for n in range(32):
        if n<2:
            q=(0,M)[n]
            # Offset is unknown on the first query, fixed by its response.
            p=[512]*12 if n==0 else [int(not y[0])*1024]*12
            event=dict(strategy='opening',p=p)
        else:
            X,Y=_prefix(x,y)
            omit=np.minimum(X,M-X)
            candidates=balanced
            score=_codes(features,X)
            tallies['scanned']+=len(score)
            dist,exact,info=_active_model(lib,X,Y)
            if info:
                tallies['searches']+=1
                tallies['attempts']+=info['tried']
                tallies['nodes']+=info['nodes']
                tallies['simulated_trajectories']+=info.get('draws',0)*2048
            event=dict(search=info)
            if dist is not None and exact:
                candidates=np.arange(2048)
                entropy=_uncertainty(dist)
                tallies['scanned']+=len(candidates)
                entropy[omit]=-1
                if entropy.max()>1e-8:
                    score=entropy
                    pred=dist
                    event['strategy']='joint'
                else:
                    candidates=balanced
                    pred=dist[:,balanced]
                    event['strategy']='resolved'
            else:
                approx,masses=_local(lib,X,Y,features)
                tallies['latent_pair_tests']+=12*220**2
                tallies['conditional_draw_limit']+=12*2*160
                pred=approx if dist is None else .65*approx+.35*dist[:,balanced]
                event.update(strategy='relax',mode=masses)
                score=.88*_uncertainty(pred)+.12*score
            score[np.isin(candidates,omit)]=-1
            j=int(np.round(score,12).argmax())
            q=int(candidates[j])
            p=pred[:,j] if not y[0] else 1-pred[:,j]
            event.update(p=np.rint(1024*p).astype(int).tolist(),value=float(score[j]),
                         menu=len(candidates),scores=_digest(score.tobytes()))
        events.append(dict(event,n=n,before=_digest([x,y,q])))
        reply=ask(q)
        x.append(q)
        y.append(reply)
    _prefix(x,y)
    return dict(x=x,y=y,events=events,work=tallies)
