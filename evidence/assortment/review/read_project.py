"""Audit rank support, paid compatibility and sampled synthetic utility of emitted choices."""
from collections import Counter
from itertools import product, combinations_with_replacement
from math import comb, prod, factorial
import ctypes
import json
import os
import numpy as np
if __package__:
    from . import read_rival as rr
    from .read_tapes import args, check, archive, verify, tally
else:
    import read_rival as rr
    from read_tapes import args, check, archive, verify, tally

ALL=np.arange(256)
CONTAINS=((ALL[:,None]&ALL)==ALL).astype(float)
LUT=rr.IDX
K=rr.K


def catalogue(bank,measure):
    members=bank['members']
    count=mass=0
    for leaf in bank['leaves']:
        multiplicity=Counter(leaf)
        count+=prod(comb(len(members[z])+c-1,c) for z,c in multiplicity.items())
        labelled=factorial(6)*prod(len(members[z])**c for z,c in multiplicity.items())
        mass+=labelled//prod(factorial(c) for c in multiplicity.values())
    check(abs(measure*720-mass)<1e-5+1e-12*mass,'ordered volume')
    modes=None
    if count<=2000:
        hist=Counter()
        for leaf in bank['leaves']:
            choices=[combinations_with_replacement(members[z],c) for z,c in Counter(leaf).items()]
            for pick in product(*choices):
                ids=sum(pick,())
                key=(np.uint32(1)<<(3*rr.MENU[1:,ids].astype('u4'))).sum(1).tobytes()
                hist[key]+=1
        check(sum(hist.values())==count)
        modes=len(hist)
    return dict(unordered=count,ordered=mass,static_functions=modes)


def compiled(name):
    f=getattr(ctypes.CDLL(os.environ['ASSORTMENT_READ_SCAN']),name)
    f.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
    f.restype=None
    return f


def forecast(words):
    w=np.ascontiguousarray(words,dtype='u1')
    out=np.empty((len(w),K),dtype='u1')
    check(w.shape==(len(w),6) and w.min() and rr.MENU.shape==(256,K))
    check(rr.MENU.flags.c_contiguous and rr.MENU.dtype==np.uint8)
    compiled('fresh')(rr.MENU.ctypes.data,w.ctypes.data,len(w),K,out.ctypes.data)
    probe=np.arange(0,K,97)
    check(np.array_equal(out[:,probe],rr.predict(words,1,probe)))
    return out


def static(weights,current):
    # Weight of selecting item j when still unplaced on precisely S.
    # Sum over all offered subsets of S containing j, then choose the best suffix for S.
    w=np.zeros((256,8))
    w[1:]=weights
    w*=np.arange(256)[:,None]>>np.arange(8)&1
    values=CONTAINS@w
    best=np.zeros(256)
    front=np.zeros(256,int)
    for s in range(1,256):
        best[s]=-1.
        for i in range(8):
            if s & (1<<i):
                z=best[s^(1<<i)]+values[s,i]
                if z>best[s]+1e-12:
                    best[s],front[s]=z,i
    if weights[np.arange(255),rr.MENU[1:,current]].sum()+1e-12>=best[-1]:
        return current
    s=255
    winner=[]
    while s:
        winner.append(front[s])
        s^=1<<front[s]
    return LUT[tuple(winner)]


def replay(m,y,group,draws,raw,work,expected):
    if not m and np.all(y.max(axis=1)==6):
        check(len(group[0])==1 and work['estimate']==work['medoid_estimate']==1.)
        check(work['medoid']==expected==[0,[rr.P[group[0][0]].tolist()]*6])
        return
    words,weights=rr.diagnostic(m)
    scale=weights/weights.sum()
    n=len(words)
    check(n==work['scenarios'] and work['draws']==len(draws)==1024)
    # The empirical survival function at each candidate count is the next vote's utility.
    candidates,freq=np.unique(draws,axis=0,return_counts=True)
    counts=rr.unpack(rr.histogram(words,m,candidates))
    payoff=np.zeros((n,8,7))
    for k in range(6):
        payoff[:,:,k]=np.einsum('nci,c->ni',counts>k,freq)*scale[:,None]/1024
    utility=np.zeros(len(candidates))
    for k in range(6):
        utility+=np.einsum('nci,ni->c',counts>k,payoff[:,:,k])
    j=0
    for i in range(1,len(candidates)):
        if utility[i]>utility[j]+1e-12:
            j=i
    check(abs(utility[j]/6-work['medoid_estimate'])<1e-11)
    check(work['medoid']==[m,rr.P[candidates[j]].tolist()],'medoid')
    winner=candidates[j]
    best=utility[j]
    restarts=edits=moves=0
    if best<6.-1e-10:
        table=forecast(words) if m else rr.MENU[1:]
        if m:
            scan=compiled('scan')
            scores=np.empty(K)
        # Removing one voter, assign the best available next marginal benefit.
        for trial in range(1 if m else 5):
            restarts+=1
            state=candidates[j if trial==0 else raw[trial-1]%len(candidates)].copy()
            for sweep in range(2 if m else 8):
                changed=False
                for s in range(6):
                    seat=(s+trial)%6
                    old=state[seat]
                    others=table[:,np.delete(state,seat)]
                    total=(others[:,:,None]==np.arange(8)).sum(1)
                    marginal=np.take_along_axis(payoff,total[:,:,None],axis=2)[:,:,0]
                    if m:
                        f=np.ascontiguousarray(marginal,dtype='f4')
                        scan(table.ctypes.data,f.ctypes.data,n,K,scores.ctypes.data)
                        permitted=np.arange(K) if not sweep else group[0]
                        z=permitted[scores[permitted].argmax()]
                        moves+=len(permitted)+1
                        if scores[old]+1e-10>=scores[z]:
                            z=old
                    else:
                        z=static(marginal,old)
                        moves+=1024
                    if z!=old:
                        state[seat]=z
                        edits+=1
                        changed=True
                if not changed:
                    break
            final=rr.unpack(rr.histogram(words,m,np.sort(state)[None]))[:,0]
            objective=sum(payoff[:,:,k][final>k].sum() for k in range(6))
            if objective>best+1e-12:
                best=objective
                winner=np.sort(state)
    check((moves,restarts,edits)==tuple(work[k] for k in ('moves','restarts','edits')),
          ('counters',moves,restarts,edits,work['moves'],work['restarts'],work['edits']))
    check(expected==[m,rr.P[winner].tolist()],'projection')
    check(abs(best/6-work['estimate'])<1e-11,'risk')


def audit(root,d):
    result=Counter()
    changed={}
    for t,row in zip(archive(root,'buy-'+d),archive(root,'challenge-'+d)):
        verify(d,t)
        check(row['sha']==t['sha'])
        m,y=rr.registered(t)
        table=None
        for n,suf in ((16,''),(32,'-cold')):
            v=row['arms']['project'+suf]
            work=v['work']
            u=row['arms']['medoid'+suf]
            if d=='rival':
                alt=row['arms']['identity'+suf]
                check(alt['raw']==v['raw'] and alt['work']==work)
            check(work==u['work'] and work['medoid']==u['spec'])
            check(m==work['mode']==v['spec'][0]==u['spec'][0] and work['offset']==t['y'][0].index(6))
            for key,a in (('error',v),('medoid_error',u)):
                gap=int(np.abs(tally(a['spec'],t['x'][:n])[:,-1]-y[:n]).sum())
                check(work[key]==gap)
                result[key+'_positive']+=int(gap>0)
            check(work['medoid_error']==0)
            result['decisions']+=1
            check(work['constant_checks']==(n if not m and work['offset']<2 else 0))
            if work['literal']:
                check(not m and work['offset']<2 and u['spec']==v['spec']==[0,[list(range(8))]*6])
                result['literal']+=1
                continue
            if table is None:
                table=rr.choices(t['x'])[m]
            check(work['table_entries']==255*K and work['paid_checks']==2*n)
            group=rr.classes(table[:n],y[:n],work)
            if not work['exhausted']:
                check(work['chain'] and work['chain_exact'] and not work['chain_loss'])
                check(work['nodes']>work['record_limit'] or work['mask_work']>work['mask_limit'] or
                      work['leaves']==work['leaf_limit'])
                check(work['pair_updates']>=3328 and
                      work['pair_intersections']==work['pair_updates']*n*((work['classes']+63)//64))
                result['chain']+=1
                continue
            check(not work['chain'])
            result['exhaustive']+=1
            bank={}
            draws,raw=rr.support(group,y[:n],work,1024,bank)
            result['covers']+=work['leaves']
            if d=='rival':
                if t['k'] in ('Static','Sticky'):
                    changed[f"{t['g']} {t['k']} {n}"]=catalogue(bank,work['mass'])
                replay(m,y[:n],group,draws,raw,work,v['spec'])
                result['objective_checked']+=1
    return dict(totals=dict(result),changed=changed)


if __name__=='__main__':
    a=args()
    print(json.dumps({d:audit(a.root,d) for d in a.schedules},indent=2,sort_keys=True))
