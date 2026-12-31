"""Read-only Joint selection cross-check on the separate cover reader's banks."""
import argparse
from collections import Counter
from pathlib import Path
import gzip
import json
import numpy as np
if __package__:
    from . import read_proposal as prior
else:
    import read_proposal as prior

check=prior.check
FORECAST=('learned','ratio','swap','zero')
SELECTORS=FORECAST+('first','mean','medoid')
ARMS=SELECTORS+('identity',)
DENOM=np.array([512]*4+[1,1024,1024])*12*96


def load(path):
    with gzip.open(path,'rt') as f:
        records=json.load(f)
    index={}
    for r in records:
        tag=(r['b'],r['g'],r['k'],r['n'])
        raw=bytes.fromhex(r['bank'])
        check(tag not in index and len(raw)==12288 and prior.key(raw)==r['sha'],'bank seal')
        bank=np.frombuffer(raw,'<u2').reshape(1024,6)
        check(bank.max()<40320,'rank bound')
        index[tag]=bank
    return index


def posterior_loss(profiles):
    # A frequency table at each (scenario, item) gives all seven costs of
    # predicting 0..6. Evaluate the 1,024 predictions by indexed lookup.
    table=profiles.transpose(0,2,1).reshape(-1,profiles.shape[1])
    axes=np.arange(7)
    freq=np.stack([(table==n).sum(1) for n in axes],axis=1)
    costs=freq@np.abs(axes[:,None]-axes)
    return np.take_along_axis(costs,table,axis=1).sum(axis=0)


def minimize(hits,loss):
    viable=np.flatnonzero(hits==max(hits))
    j=int(viable[loss[viable].argmin()])
    return j,int(loss[j])


def prices(record,expected):
    log=record['work']
    if expected is not None:
        check(expected==log['generator'],'shared generation')
    a,b,c=log['generator'],log['selection'],record['cost']
    for u in [a,b,c]:prior.clocks(u)
    check(a['cpu']+b['cpu']<=c['cpu'] and a['wall']+b['wall']<=c['wall']
          and max(a['kib'],b['kib'])<=c['kib'],'stage cost')
    return {k:v for k,v in log.items() if k not in ('generator','selection')}


def forecast(m,obs,t,b,w,old,fake):
    p,rec=prior.distribution(obs,t,b,w,False)
    _,ex,stream=prior.inverse(p,len(obs))
    counts=np.array([np.bincount(row[ex],minlength=8) for row in fake])*6
    stamp=prior.sig(counts,'<i4')
    check(stream==old['quantiles'] and stamp==old['estimate'] and
          prior.sig(ex,'<u2')==old['sampled'],'prior random tape or forecast')
    check(all(old[k]==v for k,v in rec.items()),('previous forecast',m))
    return counts,dict(estimate=stamp,tape=stream,correction=rec)


def audit_prefix(group,tape,program,earlier,n,weights,banks,stats,comparisons):
    suffix='-cold' if n==32 else ''
    x,y=tape['x'][:n],tape['y'][:n]
    seal=prior.key([x,y])
    a={m:program['arms'][m+suffix] for m in ARMS}
    obs,t,allowed,law,direct=prior.observations(x,y)
    tag=(group,tape['g'],tape['k'],n)
    check((tag in banks)==(direct is None),'direct fit and bank membership')
    costs=a['learned']['work']['generator']
    actual={}
    for m,r in a.items():
        check(r['prefix']==seal and prior.key(r['raw'].encode())==r['sha'] and
              len(r['raw'].encode())==r['bytes'],'prefix or graph seal')
        actual[m]=prices(r,None if m=='identity' else costs)
        stats.update(releases=1,pre_head_miss=int(r['cost']['cpu']>5 or r['cost']['kib']>512*1024))
    check(a['learned']['raw']==a['identity']['raw'] and actual['learned']==actual['identity'],'identity')
    stats.update(prefixes=1,replays=1)
    if direct is not None:
        check(all(actual[m]=={'common':True} and r['spec']==direct for m,r in a.items()),'direct shortcut')
        stats['common']+=1
        return
    bank=banks.pop(tag)
    candidates=prior.counts(t,bank)
    # Overlap equals seats minus half the L1 residual for each observation.
    errors=np.abs(candidates-obs[:,None,:]).sum(axis=(0,2))
    check((errors%2==0).all(),'residual units')
    hits=n*6-errors//2
    source=prior.reference(law)
    predicted=prior.counts(source,bank)
    counters=actual['learned']['work']
    if counters[6] or counters[15]:
        check(np.all(errors==0),'claimed support')
    base=dict(bank=prior.sig(bank,'<u2'),paid=prior.sig(hits,'<u2'),work=counters,
              exhausted=bool(counters[6]),peak=int(hits.max()),exact=int((errors==0).sum()),
              distinct=len(set(map(tuple,np.sort(bank,axis=1)))),common=False,
              synthetic=prior.sig(predicted,'u1'))
    stats.update(nontrivial=1,sampled_profiles=1024,exact_paid=int((errors==0).sum()),
                 duplicate_profiles=1024-base['distinct'],peak_ties=int(np.sum(hits==hits.max())),
                 truncated=int(not counters[6]),seed_not_exact=int(bool(counters[14]) and not counters[15]))
    losses=[]
    picked=[]
    for method in SELECTORS:
        fields=base.copy()
        if method in FORECAST:
            previous=earlier['arms'][method+suffix]
            check(previous['prefix']==seal,'prior prefix lock')
            target,metadata=forecast(method,obs,t,allowed,weights[method],previous['work'],source)
            fields.update(metadata)
            score=np.abs((predicted<<9)-target[:,None,:]).sum(axis=(0,2))
            stats.update(forecasts=1,probabilities=40320,additional_draws=512)
        elif method=='mean':
            target=predicted.sum(axis=1)
            score=np.abs(target[:,None,:]-1024*predicted).sum(axis=(0,2))
        elif method=='medoid':
            score=posterior_loss(predicted)
        else:
            score=np.zeros(1024,dtype=int)
        chosen,best=minimize(hits,score)
        fields.update(choice=chosen,best=best,loss=prior.sig(score,'<i8'))
        for name in ((method,'identity') if method=='learned' else (method,)):
            check(set(actual[name])==set(fields),'method schema')
            for field,value in fields.items():
                check(actual[name][field]==value,(name,field))
            check(a[name]['spec']==[law,prior.ranks()[0][bank[chosen]].tolist()],'selected program')
        losses.append(score)
        picked.append(chosen)
        stats['equal_minima_'+method]+=int(np.sum((hits==hits.max())&(score==best)))
    # Each column's loss is evaluated on every row's selected program.
    objective=np.stack(losses,axis=1)[picked]
    excess=objective-np.diag(objective)[None]
    check(np.all(excess>=0),'minimum on paid maximizers')
    selected=np.sort(bank[picked],axis=1)
    rows=np.arange(len(SELECTORS))
    sampled=predicted[:,picked]
    comparisons['n']+=1
    comparisons['excess']+=excess
    comparisons['optima']+=excess==0
    comparisons['same_index']+=np.equal.outer(picked,picked)
    comparisons['same_profile']+=np.all(selected[:,None,:]==selected[None,:,:],axis=2)
    comparisons['same_scenarios']+=np.all(sampled[:,:,None]==sampled[:,None,:],axis=(0,3))
    comparisons['minima']+=objective[rows,rows]


def run(root,states,path):
    weights=[prior.parameters(root,states,h) for h in range(8)]
    banks=load(path)
    details={}
    size=len(SELECTORS)
    matrices={n:{k:np.zeros((size,size),dtype=np.int64)
                 for k in ('excess','optima','same_index','same_profile','same_scenarios')}
              for n in (16,32)}
    for table in matrices.values():
        table.update(n=0,minima=np.zeros(size,dtype=np.int64))
    for group in prior.ALL:
        dataset=[prior.read(root,a+'-'+group) for a in ('buy','joint','proposal')]
        roster=[(g,k) for g in range(1013200,1013208) for k in prior.TYPES]
        for records in dataset:
            check([(z['g'],z['k']) for z in records]==roster,'unit roster')
        for t,a,old in zip(*dataset,strict=True):
            check(t['sha']==a['sha']==old['sha']==prior.key([t['x'],t['y']]),'tape')
            check(a['audit']=='learned' and set(a['arms'])=={m+suffix for m in ARMS
                  for suffix in ('','-cold')},'arm roster')
            for n in (16,32):
                q=details.setdefault(group+'/'+str(n),Counter())
                try:
                    audit_prefix(group,t,a,old,n,weights[t['g']-1013200],banks,q,matrices[n])
                except Exception as exc:
                    raise ValueError((group,t['g'],t['k'],n)) from exc
    check(not banks,'unused cover rows')
    for m in matrices.values():
        m['mean_gap']=(m['excess']/DENOM[None,:]/m['n']).tolist()
        for k,v in m.items():
            if isinstance(v,np.ndarray):
                m[k]=v.tolist()
    return dict(checks=details,selectors=SELECTORS,cross=matrices)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('banks',type=Path)
    ap.add_argument('--root',type=Path,default=Path('assortment'))
    ap.add_argument('--states',type=Path,default=Path('work/.cache/assortment/checks'))
    args=ap.parse_args()
    print(json.dumps(run(args.root,args.states,args.banks),sort_keys=True,separators=(',',':')))
