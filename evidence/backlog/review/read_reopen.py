"""Delayed branches, proposal inputs, calibrated releases and decision changes."""
import argparse
from collections import Counter,defaultdict
from math import log,exp
from pathlib import Path
import numpy as np
from backlog.review import (read_math as m,read_deploy as d,read_model as r,
                            read_challenge as rival,read_practice as rp,read_binding as rb)
if __package__:
    from . import read_mix as mix
else:
    import read_mix as mix

check=m.check
START=965200
ROSTER=('freeze','stop24-cold','open-cold','identity-cold')
EXTRA=('paired-cold','mutate-cold','replay-cold')
RATES={t:log(1+.1*t) for t in range(-8,9)}


def source(g,k):
    check(START<=g<START+8 and k in m.LAWS,'delayed group')
    rng=m.rng(g)
    loads=[0,2]+rng.choice([-2,-1,1,2],12).tolist()
    slot=int(rng.integers(1,14))
    flip=1-int(rng.integers(2))*2
    if k in ('Hold','Undo'):
        return [-1,loads,m.HOLD if k=='Hold' else m.UNDO,m.READ],flip
    return [slot if k=='Stripe' else 0,[],[],[]],{'Keep':1,'Flip':-1}.get(k,flip)


def actual(source,x,uniforms):
    rule,h=source
    # Fill the unobserved suffix with negative replies. The forecast at i
    # depends only on replies strictly preceding i.
    y=-np.ones_like(x)
    z=np.empty_like(y)
    for i in range(x.shape[1]):
        z[:,i]=h*m.trajectory(rule,x[:,:i+1],y[:,:i+1])[:,i]
        y[:,i]=np.where(uniforms[:,i]*20<10+z[:,i],1,-1)
    check(np.array_equal(z,h*m.trajectory(rule,x,y)),'prefix')
    return y,z


def verify_purchase(t,base,branch,truth,u,bill):
    n=16 if branch=='onset' else 32
    x=[m.OPEN[j%2] if j<16 or branch!='late' else [3+2*((j-16)%13)]*12 for j in range(n)]
    y=actual(truth,np.asarray(x),u[:n])[0].tolist()
    stamps=[m.sig([x[:j],y[:j],w]) for j,w in enumerate(x)]
    check(m.pack([x,y])==m.pack([t['x'],t['y']]) and t['sha']==m.sig([x,y])
          and t['seals']==stamps,'trajectory')
    cost=t['incremental']
    if base is not None:
        check(all(t[k][:16]==base[k] for k in ('x','y','seals')),'base')
        cost=m.total(base['cost'],cost)
    check(t['cost']==cost and t['ok']==m.eligible(cost) and t['moves']==14*n
          and t['additional_moves']==224,'meter')
    bill.update(moves=t['additional_moves'],orders=16,replies=192,fields=384,purchases=1,
                seals_checked=n,missed=int(not t['ok']),cpu=t['incremental']['cpu'])


def supplied(t,label):
    x,y=t['x'],t['y']
    if label=='freeze':
        return x[:16],y[:16]
    if label=='stop24-cold':
        return x[:24],y[:24]
    if label=='replay-cold':
        return x[:16]*2,y[:16]*2
    if label=='mutate-cold':
        return x,y[:24]+[[-v for v in w] for w in y[24:]]
    check(label in ('open-cold','identity-cold','paired-cold'),'proposal label')
    return x,y


def one_coordinate(lib,x,y,counts):
    """All nonzero requests of an order address a single type."""
    n=len(x)
    x,y=np.asarray(x),np.asarray(y)
    check(np.all(x==x[:,:1]),'one-coordinate')
    raw,rounding=rp.bank(lib,[x],[y],3)
    p=rb.features(lib,[x],[y],3,raw)[0,:,:,:4]
    counts.update(raw_half=rounding[0],raw_round=rounding[1])
    bank=raw[0]
    values,weights=mix.evidence(x,y,bank,counts)
    fixed,ll=mix.fixed(x,y)
    # The conditional one-coordinate correction now integrates exactly.
    # Also replay in scalar chronological order to verify the floating seal.
    target=np.empty(18)
    for j,arc in enumerate(r.DENIAL):
        d1=m.trajectory([-1,[0]+[1]*13,[list(arc),[1,2,3]],m.READ],x,y)*y
        relative=[[0.]*4 for _ in range(14)]
        base=0.
        for key,coeff in zip((x[:,0]//2).tolist(),d1.tolist(),strict=True):
            if key==0:
                check(not any(coeff),'zero word')
                continue
            seed=int(bank[j,key])
            for v in coeff:
                fitted=RATES[v*seed]
                base+=fitted
                if v:
                    for i,w in enumerate((-2,-1,1,2)):
                        relative[key][i]+=RATES[v*w]-fitted
        for k,q in enumerate(relative[1:],1):
            z=[q[0],q[3]] if k==1 else q
            high=max(z)
            a=[exp(a-high) for a in z]
            mass=a[0]+a[1] if k==1 else ((a[0]+a[1])+a[2])+a[3]
            base+=high+log(mass/len(z))
        target[j]=base
    check(np.allclose(values,target,rtol=0,atol=1e-10),'diagonal evidence')
    arr=np.stack((target/10,(target-target.max())/5,p.max(-1).mean(-1),
                  np.abs(weights).mean(-1)),axis=-1)
    counts.update(recomputed_proposals=1,routes=18)
    return (m.sig(raw.tobytes()),m.sig(arr.tobytes()),weights,values,fixed,ll,
            bool(ll>bank[:,14].max()*x.size))


def route(spec):
    return spec[2][0] if spec[0]<0 else None


def grade(t,fit,graded,goal,bills):
    check(t['sha']==fit['sha']==graded['sha'] and not graded['extras'] and
          graded['goals']==[m.sig(v.astype('i1').tobytes()) for v in goal] and
          fit['arms'].keys()==graded['arms'].keys(),'grade join')
    m.eligible(graded['cost'])
    block=d.exercise(t,goal)
    stats={}
    for label,item in fit['arms'].items():
        check(all(item[k]==w for k,w in r.bytecode(item['spec']).items()),'program')
        n=16 if label=='freeze' else 32
        check(item['prefix']==m.sig([t['x'][:n],t['y'][:n]]),'decision prefix')
        paid,forecast=d.evaluate(item,block,stats,bills)
        results=graded['arms'][label]
        check(set(results)==({'16','32'} if n==16 else {'32'}),'graded horizons')
        for point,q in results.items():
            d.grade(t,item,int(point),paid,forecast,goal[-1],q,bills)
        bills.update(programs=1,build_cpu=item['cost']['cpu'])


def same(a,b):
    return {k:v for k,v in a.items() if k!='cost'}=={k:v for k,v in b.items() if k!='cost'}


def branch(lib,which,t,fit,grades,goal,seal,counts,cache):
    arms=fit['arms']
    check(set(arms)==set(ROSTER+(EXTRA if which=='late' else ())) and
          same(arms['identity-cold'],arms['open-cold']),'branch methods')
    check(fit['sequential']==m.total(*(arms[k]['cost'] for k in ROSTER[:3])),'rebuild time')
    counts.update(sequential_cpu=fit['sequential']['cpu'])
    for label,item in arms.items():
        work=item['work']
        a,b=supplied(t,label)
        key=m.sig([a,b])
        check(work['input_sha']==key,'proposal seal')
        if key not in cache:
            cache[key]=one_coordinate(lib,a,b,counts)
        raw,extra,weights,values,fixed,base,bypass=cache[key]
        check(work['bank']==raw and work['extra']==extra,'summary hashes')
        tag='paired' if label=='paired-cold' else 'live'
        if tag=='live':
            check(work['prior']==seal,'prior identity')
        spec=mix.decision(work,tag,len(a),values,weights,fixed,base,bypass)
        check(spec==item['spec'],'emit decision')
        counts.update(proposal_checks=1,direct_bypasses=int(bypass))
    grade(t,fit,grades,goal,counts)


def diagnosis(truth,items,goals,group,effects,quality):
    rule,h=truth
    z=goals[-1]
    outcomes={}
    for label,(actor,result) in items.items():
        spec=actor['spec']
        answer=result['head']*m.trajectory(spec,*goals[:2])
        outcomes[label]=answer
        quality[group+'/'+label].update(cases=1,ae=result['ae'],reached=int(result['q']>=.95),
                direct=int(spec[0]>=0),denial_right=int(route(rule)==route(spec)),
                all_exact=int(m.signature(rule,h)==m.signature(spec,result['head'])))
    new,grade=items['open']
    ns=new['spec']
    w=new['work']
    for label in ('freeze','stop24','mutate','replay','neutral'):
        old,result=items[label]
        previous=old['spec']
        log=old['work']
        e=effects[group+'/'+label]
        changed=route(previous)!=route(ns)
        err=np.abs(z-outcomes[label])
        now=np.abs(z-outcomes['open'])
        # A first-error credit at a fixed position can hide a new earlier
        # mistake. Count both the token repair and strict prefix extension.
        old_length=(err==0).cumprod(1).sum(1)
        new_length=(now==0).cumprod(1).sum(1)
        bad=np.flatnonzero(old_length<z.shape[1])
        e.update(first_failed_words=len(bad),
                 first_position_repaired=int((now[bad,old_length[bad]]==0).sum()),
                 prefix_extended=int((new_length>old_length).sum()),
                 prefix_shortened=int((new_length<old_length).sum()))
        e.update(cases=1,bank=int(log['bank']!=w['bank']),extra=int(log['extra']!=w['extra']),
          rank=int(log['index']!=w['index']),bypass_change=int(log['bypass']!=w['bypass']),
          program=int(new['sha']!=old['sha']),denial=int(changed),
          gains=int(previous[1]!=ns[1]),head=int(result['head']!=grade['head']),
          feature=int(result['feature']!=grade['feature']),
          prediction=int(result['prediction']!=grade['prediction']),
          wins=int(result['ae']>grade['ae']),losses=int(result['ae']<grade['ae']),
          errors_before=int((err>0).sum()),repaired=int(((err>0)&(now==0)).sum()),
          new_errors=int(((err==0)&(now>0)).sum()),
          improved=int((err>now).sum()),worse=int((err<now).sum()))
        if group=='dynamic':
            old_wrong=route(previous)!=route(rule)
            right=route(ns)==route(rule)
            check(previous[0]==ns[0]==-1,'unconditional dynamic arm')
            original=h*np.array(rule[1][1:])
            prior=result['head']*np.array(previous[1][1:])
            after=grade['head']*np.array(ns[1][1:])
            e.update(gain_errors_before=int((prior!=original).sum()),
                     gain_repairs=int(((prior!=original)&(after==original)).sum()),
                     gain_regressions=int(((prior==original)&(after!=original)).sum()))
            e.update(denial_wrong_before=int(old_wrong),denial_repaired=int(old_wrong and right),
                     denial_broken=int(not old_wrong and not right))


def run(root,lib):
    stems=['buy-onset','buy-late','buy-neutral','reopen-late','reopen-neutral',
           'grade-reopen-late','grade-reopen-neutral','pooled-late','grade-pooled-late']
    data=[m.read(root,filename,START) for filename in stems]
    original=m.read(root,'mix-plain')
    bills=defaultdict(Counter)
    quality=defaultdict(Counter)
    effects=defaultdict(Counter)
    starts={}
    twins=Counter()
    for i,row in enumerate(zip(*data,strict=True)):
        first,late,neutral,fit,quiet,grades,other,pooled,pooled_grade=row
        g,k=first['g'],first['k']
        try:
            truth=source(g,k)
            u=m.rng(g+100000).random((32,12))
            for t,buyer in ((first,'onset'),(late,'late'),(neutral,'neutral')):
                verify_purchase(t,None if t is first else first,buyer,truth,u,bills['buy'])
            rng=m.rng(g+200000)
            x=rng.integers(28,size=(256,24))
            goals=(x,*actual(truth,x,rng.random(x.shape)))
            seal=original[i]['arms']['live']['work']['prior']
            cache={}
            branch(lib,'late',late,fit,grades,goals,seal,bills['late'],cache)
            branch(lib,'neutral',neutral,quiet,other,goals,seal,bills['neutral'],cache)
            check(same(fit['arms']['freeze'],quiet['arms']['freeze']),'onset consistency')
            if k in ('Hold','Undo'):
                check(not any(fit['arms']['freeze']['spec'][1]),'zero-evidence gains')
                if k=='Hold':
                    starts[g]=(first,late,neutral,fit,quiet)
                else:
                    one,signal,blank,pre,rest=starts[g]
                    check(first['sha']==one['sha'] and neutral['sha']==blank['sha']
                          and all(same(v,rest['arms'][label]) for label,v in quiet['arms'].items())
                          and same(fit['arms']['freeze'],pre['arms']['freeze'])
                          and all(fit['arms']['replay-cold'][w]==pre['arms']['replay-cold'][w]
                                  for w in d.BRIEF+('work',)),'blind twins')
                    diff=np.argwhere(np.array(late['y'])!=np.array(signal['y']))
                    twins.update(groups=1,observed_by_24=int(len(diff) and diff[0,0]<24),
                                 observed_by_32=int(bool(len(diff))))
            check(set(pooled['arms'])=={'rival-cold'},'pooled roster')
            rival.unit(late,pooled['arms']['rival-cold'],32,bills['pooled'])
            grade(late,pooled,pooled_grade,goals,bills['pooled'])
            items={label.removesuffix('-cold'):(a,grades['arms'][label]['32'])
                   for label,a in fit['arms'].items() if label!='identity-cold'}
            items['neutral']=(quiet['arms']['open-cold'],other['arms']['open-cold']['32'])
            items['pooled']=(pooled['arms']['rival-cold'],pooled_grade['arms']['rival-cold']['32'])
            items['initial']=(fit['arms']['freeze'],grades['arms']['freeze']['16'])
            group='dynamic' if k in ('Hold','Undo') else 'direct'
            diagnosis(truth,items,goals,group,effects,quality)
        except Exception as exc:
            raise ValueError((g,k)) from exc
    return dict(bills=bills,twins=twins,quality=quality,effects=effects)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('library',type=Path)
    args=ap.parse_args()
    print(m.pack(run(args.root,rb.native(args.library))).decode())
