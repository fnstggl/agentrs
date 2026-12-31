"""Reconstruct proposal and crossover records. No producer, grader or model imports."""
import argparse
from collections import Counter
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import numpy as np

ALL=('pairs','rival','plain','breadth','wide')
TYPES=('Keep','Code','Single','Static','Sticky')
MODES=('flat','ratio','zero','early','middle','learned','swap','identity')
RELEASE={m:(m,m,'forecast') for m in MODES}
RELEASE.update({m+'-paid':(m,m,'paid') for m in MODES[:-1]})
RELEASE['fixed-learned']=('ratio','learned','forecast')
RELEASE['learned-fixed']=('learned','ratio','forecast')


def check(cond,tag):
    if not cond:
        raise ValueError(tag)


def key(data):
    if not isinstance(data,bytes):
        data=json.dumps(data,sort_keys=True,separators=(',',':')).encode()
    return sha256(data).hexdigest()


def sig(a,dtype='<f8'):
    return key(np.asarray(a,dtype=dtype,order='C').tobytes())


def read(root,name):
    return json.loads(gzip.decompress((root/(name+'.json.gz')).read_bytes()))


def parameters(root,states,h):
    record=read(root,f'trained-{h}')
    rng=np.random.default_rng([99320,h])
    initial=np.concatenate([rng.normal(0,.18,192),rng.normal(0,.02,24)])
    check(record['h']==h and len(record['updates'])==500,'training roster')
    out=dict(flat=np.zeros(216),ratio=np.zeros(216),zero=initial)
    for step,label in ((5,'early'),(50,'middle'),(500,'learned')):
        raw=(states/str(h)/f'{step}.json').read_bytes()
        snap=json.loads(raw)
        check(snap['step']==step and snap['h']==h and snap['seal']==key(snap['weights']),'snapshot')
        check(snap['events'][-1]==record['updates'][step-1],'state lock')
        if step==500:
            check(record['end']==key(raw),'final state')
        for j,k in enumerate(('real','swap')):
            a=np.frombuffer(bytes.fromhex(snap['weights'][k]),dtype='<f8').reshape(3,216)[0]
            check(np.isfinite(a).all() and sig(a)==record['updates'][step-1][j][-1],'weight lock')
            if not j: out[label]=a
            elif step==500: out['swap']=a
    out['identity']=out['learned'].copy()
    return out


@lru_cache(None)
def ranks():
    table=np.array(list(permutations(range(8))),dtype=np.uint8)
    locations=np.argsort(table).T
    top=np.zeros((256,len(table)),np.uint8)
    for mask in range(1,256):
        ids=np.flatnonzero(mask & (1<<np.arange(8)))
        top[mask]=ids[locations[ids].argmin(0)]
    return table,top


def predict(x,mode):
    _,top=ranks()
    m=np.asarray(x)
    if not mode: return top[m[:,-1]]
    currently=top[m[:,0]]
    for offer in m[:,1:].T:
        keep=(offer[:,None] & (1<<currently.astype(np.uint16)))!=0
        currently=np.where(keep,currently,top[offer])
    return currently


def observations(x,y):
    masks=np.asarray(x)
    raw=np.asarray(y,dtype=np.int64)
    d=int(raw[0].argmax())
    obs=raw[:,(np.arange(8)+d)%8]
    check(masks.shape==(len(x),3) and np.all((masks>=1)&(masks<=255)),'mask bounds')
    check(obs.shape==(len(x),8) and np.min(obs)>=0 and np.all(obs.sum(axis=1)==6),'tallies')
    check(x[:2]==[[1]*3,[2]*3] and obs[0,0]==obs[1,1]==6,'opening')
    if x[2:4]==[[1,1,255],[2,2,255]]:
        mode=int(not np.array_equal(obs[2],obs[3]))
        if mode: check(obs[2,0]==obs[3,1]==6,'fixed probes')
    elif x[2]==[1,255,255]:
        mode=int(obs[2,0]==6 and x[3]==[2,255,255] and obs[3,1]==6)
        if obs[2,0]==6: check(x[3]==[2,255,255],'second flow probe')
    else:
        check(x[2]==[255]*3 and x[3][0]==x[3][1],'adaptive probes')
        omitted=(x[3][0]^x[3][2])
        check(omitted.bit_count()==1 and omitted&x[3][2],'removed label')
        k=omitted.bit_length()-1
        check(obs[2,k]>0,'positive item')
        mode=int(obs[3,k]==0)
        if not mode: check(obs[3,k]>=obs[2,k],'surviving item')
    t=predict(x,mode)
    b=(np.take_along_axis(obs,t,1)>0).all(axis=0)
    check(b.any(),'no usable ranking')
    direct=None
    if not mode and (obs.max(axis=1)==6).all():
        direct=[0,[ranks()[0][np.flatnonzero(b)[0]].tolist()]*6]
    return obs,t,b,mode,direct


@lru_cache(None)
def reference(mode):
    g=np.random.default_rng(773182)
    cases=[]
    for _ in range(48):
        one=[]
        for _ in range(6):
            size=g.integers(2,5)
            active=g.choice(8,size,replace=False)
            one.append(int((1<<active).sum()))
        cases.append(one)
    cases.extend(g.integers(1,256,(48,6)).tolist())
    return predict(cases,mode)


def distribution(obs,t,b,theta,flat):
    target=obs[2:]/6.
    table=t[2:]
    N=len(table)
    q=np.zeros(t.shape[1])
    prev=target*0
    trace=[]
    def normalized(x):
        v=np.exp(x-np.max(x))
        return v/np.sum(v)
    for j in range(0 if flat else 4):
        weights=normalized(q)
        forecasts=np.array([np.bincount(row,weights=weights,minlength=8) for row in table])
        trace.append(sig(forecasts))
        if j==0: initial=forecasts
        ratio=np.log((target+.02)/(forecasts+.02))
        inputs=np.column_stack([v.ravel() for v in
            (target,forecasts,initial,target-forecasts,ratio,
             np.full_like(prev,(j+1)/4.),prev,np.ones_like(prev))])
        hidden=np.tanh(np.matmul(inputs,theta[:192].reshape(8,24)))
        prev=(hidden@theta[-24:]).reshape(target.shape)+ratio*.25
        msg=np.zeros_like(q)
        for row,values in zip(table,prev):
            msg+=values[row]
        q+=msg/np.sqrt(N)
    p=normalized(q)
    p[~b]=0
    p/=p.sum()
    check(np.isfinite(p).all() and abs(p.sum()-1)<1.e-12,'probability')
    return p,dict(parameters=sig(theta),eligible=int(b.sum()),forecast=trace,
                  effective=1./float(p@p),mass=sig(p))


@lru_cache(None)
def variates(n):
    rng=np.random.default_rng([664891,n])
    x=rng.random(12800)
    return x,sig(x)


def inverse(p,n):
    draws,commit=variates(n)
    cdf=np.add.accumulate(p)
    cdf[-1]=1.
    ids=np.searchsorted(cdf,draws,side='right')
    check(np.all(p[ids]>0) and np.all(draws<cdf[ids]) and
          np.all(draws>=np.r_[0.,cdf][ids]),'quantile boundary')
    return ids[:12288].reshape(12,128,8),ids[12288:],commit


def profile_bank(t,y,menu):
    # A running balance of (order, bin) cells per profile. Positive cells
    # pay one unit for a whole-ranking contribution to the matching bin.
    index=t.T.astype(np.int32)+8*np.arange(len(t),dtype=np.int32)
    residual=np.tile(y.ravel(),(128,1))
    data=np.zeros((6,128),int)
    lines=np.arange(128)
    logs=[]
    changes=0
    for step,m in enumerate(menu):
        v=data[step%6]
        if step>=6:
            residual[lines[:,None],index[v]]+=1
            recovery=(residual[lines[:,None],index[v]]>0).sum(1)
        gains=(residual[lines[:,None,None],index[m]]>0).sum(2)
        winning=np.argmax(gains,axis=1)
        result=m[lines,winning]
        if step>=6:
            preserved=(gains[lines,winning]<=recovery)
            result[preserved]=v[preserved]
            changes+=int((~preserved).sum())
        v[:]=result
        residual[lines[:,None],index[v]]-=1
        logs.append([sig(m,'<u2'),sig(gains,'u1'),sig(result,'<u2')])
    bank=data.T.copy()
    pred=counts(t,bank)
    hits=np.minimum(y[:,None],pred).sum(axis=(0,2))
    check(np.array_equal(residual.reshape(128,len(y),8),y-pred.swapaxes(0,1)),'paid balances')
    return bank,hits,logs,changes


def counts(history,bank):
    picked=history[:,bank]
    return np.stack([np.sum(picked==k,axis=2) for k in range(8)],axis=2)


def propose(obs,t,b,k,theta,m):
    p,log=distribution(obs,t,b,theta,m=='flat')
    menu,sample,seal=inverse(p,len(t))
    bank,hits,steps,changes=profile_bank(t,obs,menu)
    fake=reference(k)
    response=fake[:,sample]
    estimate=6*np.stack([(response==i).sum(1) for i in range(8)],axis=1)
    log.update(quantiles=seal,common=False,updates=steps,offers=bank.astype('<u2').tobytes().hex(),
               unique=len(set(map(tuple,np.sort(bank,axis=1)))),hits=hits.tolist(),tried=12288,
               sampled=sig(sample,'<u2'),estimate=sig(estimate,'<i4'))
    return dict(p=p,log=log,bank=bank,hits=hits,counts=counts(fake,bank),estimate=estimate,changes=changes)


def choose(own,source,rule):
    hits=own['hits']
    tied=np.flatnonzero(hits==max(hits))
    index=int(tied[0])
    gain=None
    if rule=='forecast':
        score=np.sum(abs(own['counts']*512-source['estimate'][:,None]),axis=(0,2))
        index=int(tied[score[tied].argmin()])
        gain=sig(score,'<i8')
    return index,gain


def clocks(v):
    check(set(v)=={'cpu','wall','kib'} and min(v.values())>=0 and
          np.isfinite(list(v.values())).all(),'clock')


def bindings(arms,name,a,b):
    arm=arms[name]
    r=arm['work']
    check(r['shared']==arms['learned']['work']['shared'],'shared cost')
    check(r['proposal']==arms[a]['work']['proposal'],'own charge')
    if a!=b:
        check(r['extra']==arms[b]['work']['proposal'],'crossover charge')
    fields=['shared','proposal','selection']+(['extra'] if a!=b else [])
    for row in fields: clocks(r[row])
    clocks(arm['cost'])
    for q in ('cpu','wall','kib'):
        expect=[r[k][q] for k in fields]
        bound=max(expect) if q=='kib' else sum(expect)
        check(arm['cost'][q]>=bound,'combined bill')
    return {k:z for k,z in r.items() if k not in fields}


def same_profile(a,b):
    return sorted(a['spec'][1])==sorted(b['spec'][1])


def prefix(t,record,n,params,report):
    post='-cold' if n==32 else ''
    arms={s:record['arms'][s+post] for s in RELEASE}
    x,y=t['x'][:n],t['y'][:n]
    seal=key([x,y])
    obs,tbl,b,mode,direct=observations(x,y)
    made={}
    if direct is None:
        for method in MODES:
            made[method]=propose(obs,tbl,b,mode,params[method],method)
        check(made['learned']['log']==made['identity']['log'],'restart')
    for name,(a,source,rule) in RELEASE.items():
        arm=arms[name]
        check(arm['prefix']==seal,'causal prefix')
        check(key(arm['raw'].encode())==arm['sha'] and len(arm['raw'].encode())==arm['bytes'],'artifact')
        actual=bindings(arms,name,a,source)
        if direct is not None:
            check(actual=={'common':True} and arm['spec']==direct,'shared shortcut')
        else:
            picked,gain=choose(made[a],made[source],rule)
            expected=dict(made[a]['log'],choice=picked,rule=rule,gain=gain,
                          forecast_source=made[source]['log']['estimate'])
            check(set(actual)==set(expected),'decision fields')
            for field,value in expected.items():
                check(value==actual[field],(name,field))
            chosen=made[a]['bank'][picked]
            check(arm['spec']==[mode,ranks()[0][chosen].tolist()],'selected program')
        report.update(arms=1,extra_charges=int(a!=source),
                      over_fit_cap=int(arm['cost']['cpu']>5 or arm['cost']['kib']>512*1024))
    u,v=arms['identity'],arms['learned']
    for z in ('spec','raw','sha','charge','nodes','cells','bytes','prefix'):
        check(u[z]==v[z],('replay',z))
    report.update(prefixes=1,replays=1)
    if direct is not None:
        report.update(direct=1)
        return
    report.update(inferred=1)
    ref=made['learned']
    report['tested_ranks']+=len(MODES)*40320
    for m,r in made.items():
        s=r['log']
        report.update(histogram_locks=len(s['forecast']),samples=s['tried']+512,
                      menus=12,six_profiles=128,strict_improvements=r['changes'])
        if m=='identity':continue
        report['ties_'+m]+=int((r['hits']==r['hits'].max()).sum()>1)
        report['forecast_changes_'+m]+=int(not same_profile(arms[m],arms[m+'-paid']))
        report['sum_paid_max_'+m]+=int(r['hits'].max())
        if m=='learned':continue
        report['mass_diff_'+m]+=int(s['mass']!=ref['log']['mass'])
        report['bank_diff_'+m]+=int(s['offers']!=ref['log']['offers'])
        report['profile_diff_'+m]+=int(not same_profile(arms[m],v))
        report['paid_profile_diff_'+m]+=int(not same_profile(arms[m+'-paid'],arms['learned-paid']))
        report['total_variation_sum_'+m]+=float(abs(r['p']-ref['p']).sum()/2.)
    fixed=made['ratio']
    report['learned_fixed_selection_changes']+=int(not same_profile(v,arms['learned-fixed']))
    report['fixed_learned_selection_changes']+=int(not same_profile(arms['ratio'],arms['fixed-learned']))
    report['learned_best_higher']+=int(ref['hits'].max()>fixed['hits'].max())
    report['learned_best_lower']+=int(ref['hits'].max()<fixed['hits'].max())
    report['learned_best_tied']+=int(ref['hits'].max()==fixed['hits'].max())
    report['learned_selected_absent_from_ratio']+=int(
        tuple(sorted(ref['bank'][v['work']['choice']])) not in set(map(tuple,np.sort(fixed['bank'],axis=1))))


def audit(root,checkpoints,buyers):
    params=[parameters(root,checkpoints,h) for h in range(8)]
    details={}
    for name in buyers:
        tapes=read(root,'buy-'+name)
        programs=read(root,'proposal-'+name)
        required=[(g,k) for g in range(1013200,1013208) for k in TYPES]
        check([(z['g'],z['k']) for z in tapes]==required,'roster')
        for t,z in zip(tapes,programs,strict=True):
            check((t['g'],t['k'],t['sha'])==(z['g'],z['k'],z['sha']) and
                  t['sha']==key([t['x'],t['y']]),'paid lock')
            check(len(t['x'])==len(t['y'])==32 and z['audit']=='learned','tape shape')
            check(set(z['arms'])=={s+suffix for s in RELEASE for suffix in ('','-cold')},'roster arms')
            for n in [16,32]:
                label=name+'/'+str(n)
                try:
                    prefix(t,z,n,params[t['g']-1013200],details.setdefault(label,Counter()))
                except Exception as e:
                    raise RuntimeError((label,t['g'],t['k'])) from e
    return dict(rows=details,model_seals=[{k:sig(v) for k,v in p.items()} for p in params])


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('assortment'))
    ap.add_argument('--states',type=Path,default=Path('work/.cache/assortment/checks'))
    ap.add_argument('--buyers',nargs='+',default=ALL)
    opt=ap.parse_args()
    print(json.dumps(audit(opt.root,opt.states,opt.buyers),sort_keys=True,separators=(',',':')))
