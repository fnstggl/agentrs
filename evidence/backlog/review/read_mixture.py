"""Independent full sequence credit, integrated evidence and ranker replay."""
from collections import Counter
import ctypes as ct
import json
import math
from pathlib import Path
import sys
import time
import numpy as np

if __package__:
    from . import read_binding as rb, read_practice as rp
else:
    import read_binding as rb, read_practice as rp
check=rp.check
digest=rp.digest
MODES=('live','repeated','scramble','blind')


def library(path):
    lib=rb.native(path)
    lib.evidence_total.argtypes=[ct.c_int]*3+[ct.c_void_p]*5
    lib.evidence_total.restype=None
    return lib


def estimate(lib,width,x,y):
    a,b=[np.ascontiguousarray(v,dtype=np.int32) for v in (x,y)]
    proposals,_=rp.bank(lib,a,b,width)
    conditional=rb.features(lib,a,b,width,proposals)
    trend=rb.mean_gain(conditional)
    assigned=np.pad((np.sign(trend)*np.floor(.5+abs(trend))).astype(int),
                    ((0,0),(0,0),(1,0)))
    ll=np.empty(proposals.shape[:2])
    lib.evidence_total(width,a.shape[1],len(a),
                       *[v.ctypes.data for v in (rp.ARCS[width],a,b,proposals,ll)])
    check(np.isfinite(ll).all(),'evidence')
    summary=np.stack((ll/10,(ll-ll.max(1)[:,None])/5,
                      conditional[...,:4].max(-1).mean(-1),abs(assigned).mean(-1)),axis=-1)
    return proposals,assigned,summary,ll


def transform(rows,summary,blind):
    x=rp.inputs(rows[...,14:32],blind)
    a=np.zeros_like(summary) if blind else summary
    return np.concatenate((x,a,a-a.mean(axis=-2,keepdims=True)),axis=-1),a[...,0]*10


def state(h):
    values=np.zeros((4,3,46,48))
    values[:,0,:45]=np.random.default_rng([315499,h]).standard_normal((45,48))*.12
    return values


def normalize(z):
    x=z-z.max(-1,keepdims=True)
    return x-np.log(np.exp(x).sum(axis=-1,keepdims=True))


def infer(params,features):
    x,prior=features
    h=np.tanh(np.matmul(x,params[:44])+params[44])
    return normalize(prior+np.matmul(h,params[45])),h


def objective(w,inputs,total):
    prior,h=infer(w,inputs)
    joint=prior+total
    posterior=normalize(joint)
    loss=float((posterior-joint).mean())
    residual=(np.exp(prior)-np.exp(posterior))/len(h)
    flat=h.reshape(-1,48)
    derivative=residual.ravel()[:,None]*(1.-flat*flat)*w[45]
    grad=np.vstack((inputs[0].reshape(-1,44).T@derivative,
                    derivative.sum(0),residual.ravel()@flat))
    return loss,grad


def update(params,j,x,y):
    weights,m,s=params
    running=0.
    for i in range(5):
        batch=slice(20*i,20*i+20)
        loss,grad=objective(weights,(x[0][batch],x[1][batch]),y[batch])
        running+=loss
        m[:]=.9*m+.1*grad
        s[:]=.999*s+.001*grad*grad
        t=5*j+i+1
        weights[:]-=.003*(m/(1-.9**t))/(np.sqrt(s/(1-.999**t))+1e-8)
    return running/5.


def examples(lib,h,j,weights,stats):
    stream=rb.inputs(h,j)
    x,y=next(stream)
    buy=digest(x.tobytes()+y.tobytes())
    check(stats['observations']==buy,'regenerated prefix')
    rows,loads,extra,_=estimate(lib,2,x,y)
    check(digest(rows)==stats['frozen'],'bank')
    full,masked=(transform(rows,extra,mode) for mode in (False,True))
    prior=np.stack([infer(w,masked if k==3 else full)[0] for k,w in enumerate(weights)])
    seal=digest(prior.tobytes()+loads.astype('<i4').tobytes())
    chosen=prior.argmax(axis=2)
    u,v=next(stream)
    future=digest(u.tobytes()+v.tobytes())
    check(stats['feedback']==future,'subsequent responses')
    a=rb.matrix(lib,u,v)
    signed=np.einsum('ncwl,ncl->ncw',a,loads[:,:,1:])*v.reshape(100,1,96)
    total=np.log1p(signed/10).sum(axis=-1)
    observed=[float(total[np.arange(100),k].mean()/96.) for k in chosen]
    words=total,np.log1p(signed/10).reshape(100,6,8,12).sum(-1)
    log=dict(forecast=seal,input=buy,feedback=future,observed=observed,
             assignments=digest(chosen),evidence=digest(extra),credit=digest(total),
             new_moves=0,replayed_moves=stats['moves'])
    return (full,masked,total),log,prior,words


def cycle(h,j,params,current,first):
    summary={}
    retained=unchanged=0
    for k,name in enumerate(MODES):
        full,blind,totals=first if name=='repeated' else current
        if name=='scramble':
            indices=np.random.default_rng([615501,h,j]).random(totals.shape).argsort(axis=1)
            fixed=(indices==np.arange(6))
            retained=int(fixed.sum())
            unchanged=int(fixed.all(-1).sum())
            totals=totals[np.arange(100)[:,None],indices]
        score=update(params[k],j,blind if name=='blind' else full,totals)
        summary[name]=dict(loss=score,seal=digest(params[k,0]))
    return summary,retained,unchanged


def joint_value(prior,total):
    # Exp over all 96 relative log factors, once per candidate.
    return np.log(np.sum(np.exp(prior)*np.exp(total),axis=-1))


def derivative_check(w,features,total):
    x,b=features
    rng=np.random.default_rng(508120)
    loss,grad=objective(w,features,total)
    def direct(weights):
        h=np.tanh(np.einsum('brk,kl->brl',x,weights[:44])+weights[44])
        score=np.sum(h*weights[-1],axis=-1)+b
        q=np.exp(score-score.max(-1,keepdims=True))
        q/=q.sum(axis=1,keepdims=True)
        return float(-np.log(np.sum(q*np.exp(total),axis=-1)).mean())
    check(abs(loss-direct(w))<1.e-11,'joint normalization')
    err=0.
    for _ in range(4):
        d=rng.normal(size=w.shape)
        d/=np.linalg.norm(d)
        val=(direct(w+1e-5*d)-direct(w-1e-5*d))/2e-5
        err=max(err,float(abs(val-(d*grad).sum())))
    check(err<1.e-8,'joint gradient')
    return err


def training(root,lib,cache=None):
    old=rp.archive(root/'practice.json.gz')
    runs=rp.archive(root/'reweight.json.gz')
    check(len(runs)==8 and all(len(v)==100 for v in runs),'groups')
    charges=Counter()
    counts=Counter()
    recent=Counter()
    max_error=0.
    snaps={}
    final=[]
    for h,steps in enumerate(runs):
        params=state(h)
        snaps[h,0]=params[:,0].copy()
        for j,record in enumerate(steps):
            check(record['block']==j and digest(params)==record['old'],'state')
            case,log,prior,(total,part)=examples(lib,h,j,params[:,0],old[h]['logs'][j]['stats'])
            check(all(log[k]==record[k] for k in log),'measurement')
            if not j:
                first=case
            if j in (0,99):
                max_error=max(max_error,derivative_check(params[0,0],case[0],case[-1]))
            joint=joint_value(prior[0],total)
            separate=sum(joint_value(prior[0],part[...,a]) for a in range(8))
            counts['different_mixtures']+=int((abs(joint-separate)>1.e-10).sum())
            if j>=90:
                for k,v in zip(MODES,log['observed'],strict=True):
                    recent[k]+=v/80
                recent['joint_live']+=float(joint.mean())/(80*96)
                recent['separate_live']+=float(separate.mean())/(80*96)
                initial=normalize(case[0][1]).argmax(axis=1)
                recent['integral']+=float(total[np.arange(100),initial].mean())/(80*96)
            updates,fixed,same=cycle(h,j,params,case,first)
            check(updates==record['updates'] and record['new']==digest(params),'optimizer')
            if cache:
                p=cache/str(h)
                check(json.loads((p/f'{j}.json').read_bytes())==record,'logs')
                check((p/f'{j}.state').read_bytes()==params.tobytes(),'checkpoint')
            if j in (0,9,99):
                snaps[h,j+1]=params[:,0].copy()
            rp.cost(record['cost'],charges)
            counts.update(blocks=1,updates=20,replayed=log['replayed_moves'],new_moves=log['new_moves'],
                          scrambled_fixed_routes=fixed,scrambled_complete_rows=same,
                          schedules=100,rates=600,forecasts=57600)
        final.append(digest(params))
    return snaps,dict(meters=charges,counts=counts,ending=final,last_1000=recent,
                      max_derivative_error=max_error,receipt=digest(runs))

TRAINED={'live':(100,0),'identity':(100,0),'initial':(0,0),
         'n100':(1,0),'n1000':(10,0),'repeated':(100,1),'scramble':(100,2),
         'blind':(100,3),'guard':(100,0)}
ARMS=(*TRAINED,'integral','paired','draw')


def rational(row,design,y):
    # Exact products for the declared conditional approximation.
    from fractions import Fraction
    from math import prod
    fitted=row[1:14].astype(int)
    signed=design.astype(np.int64)*y.ravel()[:,None]
    factors=10+signed@fitted
    top=prod(factors.tolist())
    denom=10**len(signed)
    for k,g in enumerate(fitted):
        at=signed[:,k]!=0
        if not at.any():
            continue
        scales=signed[at,k]
        ref=factors[at]
        support=np.array([-2,2] if k==0 else [-2,-1,1,2])
        measures=ref[:,None]+scales[:,None]*(support-g)
        top*=sum(prod(col) for col in measures.T.tolist())
        denom*=len(support)*prod(ref.tolist())
    return Fraction(top,denom)


def rank(bank,f,mode,snapshots,h,n):
    seal=None
    if mode in TRAINED:
        block,k=TRAINED[mode]
        w=snapshots[h,block][k]
        seal=digest(w)
        scores=infer(w,transform(bank,f,mode=='blind'))[0]
    elif mode=='draw':
        scores=np.random.default_rng([129074,n]).random(18)
    else:
        scores=f[:,0]*10
        if mode=='paired':
            scores=np.where([list(v) in ([2,3,4],[3,4,0]) for v in rp.ARCS[3]],
                            scores,-1.e6)
    return int(scores.argmax()),scores.tolist(),seal


def validate_arm(item,expected,proposed,prior,baseline,prefix):
    check(item['prefix']==prefix and item['work']['prior']==prior,'selection source')
    check(abs(baseline-item['work']['baseline'])<2e-13,'static alternative')
    check(all(item['work'][k]==v for k,v in expected.items()),'decision')
    check(all(item[k]==v for k,v in rp.program(proposed).items()),'program')


def choices(root,lib,snapshots):
    from fractions import Fraction
    metrics=Counter()
    meter=Counter()
    hits=Counter()
    overlap=Counter()
    changes=Counter()
    different=[]
    for buyer in rp.BUYERS:
        tapes,previous,current=(rp.archive(root/(s+'-'+buyer+'.json.gz'))
                                for s in ('buy','rebind','mix'))
        check([(t['g'],t['k']) for t in tapes]==list(product_cases()),'unit list')
        for t,before,row in zip(tapes,previous,current,strict=True):
            check(all(t[k]==before[k]==row[k] for k in ('g','k','sha')) and
                  t['sha']==digest([t['x'],t['y']]),'source tape')
            check(set(row['arms'])=={m+s for m in ARMS for s in ('','-cold')},'arm list')
            h=t['g']-963200
            for n,suffix in ((16,''),(32,'-cold')):
                x,y=np.array(t['x'][:n]),np.array(t['y'][:n])
                prefix=digest([t['x'][:n],t['y'][:n]])
                a,w,f,raw=[r[0] for r in estimate(lib,3,[x],[y])]
                seal=digest(w.astype('<i4'))
                base=before['arms']['initial'+suffix]['work']
                previous_index=base['learned']['index']
                check(base['weights']==w.tolist() and base['learned']['bank']==digest(a),
                      'prior binding')
                integral=f[:,0]*10
                mat=rp.directions(x,y)
                ratios=[rational(v,m,y) for v,m in zip(a,mat)]
                diff=max(abs(math.log(float(v))-u) for u,v in zip(integral,ratios))
                metrics['max_log_gap']=max(metrics['max_log_gap'],float(diff))
                check(diff<1e-10,'rational evidence')
                best=max(ratios)
                exact=ratios.index(best)
                selected=int(integral.argmax())
                check(ratios[selected]==best,'integral maximum')
                metrics['integer_maximum_ties']+=int(ratios.count(best)>1)
                metrics['alternative_tied_winner']+=int(selected!=exact)
                metrics['rescale_difference']+=int(raw.argmax()!=selected)
                separate=bool(np.all((mat!=0).sum(axis=2)<=1))
                ctrl,baseline,product=rp.control(x,y)
                force=baseline>max(a[:,14])
                guard=baseline>max(f[:,0])*10/x.size
                check(force==base['learned']['bypass'],'admission')
                check(guard==(Fraction(product,10**x.size)>best),'alternative admission')
                if force!=guard:
                    changes[t['k']]+=1
                metrics.update(prefixes=1,assignments=18,weights=18*13,
                               original_bypass=int(force),guard_bypass=int(guard),
                               factorized=int(separate))
                for mode in ARMS:
                    idx,values,prior=rank(a,f,mode,snapshots,h,n)
                    bypass=guard if mode=='guard' else force
                    record=row['arms'][mode+suffix]
                    log=dict(index=idx,scores=values,integral=integral.tolist(),bank=digest(a),
                             extra=digest(f),weights=seal,control=ctrl,bypass=bypass)
                    spec=[ctrl,[],[],[]] if bypass else [-1,w[idx].tolist(),
                            [rp.ARCS[3][idx].tolist(),[1,2,3]],[2,1,1]]
                    validate_arm(record,log,spec,prior,baseline,prefix)
                    rp.cost(record['cost'],meter)
                    metrics.update(arms=1,scores=18)
                    if mode=='live':
                        live=idx
                    if mode=='initial':
                        metrics['initial_vs_integral']+=int(idx!=selected)
                    if t['k'] in ('Hold','Undo'):
                        right=[2,3,4] if t['k']=='Hold' else [3,4,0]
                        hits[mode]+=int(not bypass and rp.ARCS[3][idx].tolist()==right)
                        overlap[mode]+=int(idx==live)
                        if mode=='live':
                            metrics['structural_change_vs_rebind']+=int(idx!=previous_index)
                            if idx!=selected:
                                different.append([buyer,t['g'],t['k'],n,selected,idx])
                check(row['arms']['live'+suffix]['raw']==row['arms']['identity'+suffix]['raw'],
                      'identity')
    return dict(meters=meter,counts=metrics,admission_changes=changes,structural_correct=hits,
                structural_same_as_live=overlap,structural_edits_vs_integral=different)


def product_cases():
    for h in range(8):
        for k in rp.KINDS:
            yield 963200+h,k


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library_path')
    parser.add_argument('--root',type=Path,default=Path('backlog'))
    parser.add_argument('--cache',type=Path)
    opt=parser.parse_args()
    lib=library(opt.library_path)
    start=time.process_time()
    snap,train=training(opt.root,lib,opt.cache)
    mid=time.process_time()
    deploy=choices(opt.root,lib,snap)
    print(json.dumps(dict(training=train,selection=deploy),sort_keys=True,separators=(',',':')))
    print('Training and selection CPU seconds',mid-start,time.process_time()-mid,file=sys.stderr)
