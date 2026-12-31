"""Recalculate signed releases and endpoint receipts without production imports."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
if __package__:
    from . import mark_math as a,adaptive_read as policy
else:
    import mark_math as a,adaptive_read as policy

check=a.check
BUYERS=['uniform','persistent','cover','adaptive','ent','disagree']
METHODS=['first','vote','medoid','start','static','random']
PANEL=np.random.default_rng(76223).integers(4096,size=(64,24))


def purchases(b,t,r):
    x,y=t['x'],t['y']
    check(len(x)==len(y)==32 and x[:2]==a.OPEN and all(
        len(v)==8 and all(type(j) is int and 0<=j<limit for j in v)
        for vlist,limit in [(x,4096),(y,2)] for v in vlist),'interface')
    check(t['sha']==a.sha([x,y]) and t['prices']=={str(n):a.prices(n) for n in [16,32]},'charges')
    constructed=None
    if b=='adaptive':
        constructed,p=policy.read(x,y,t['events'])
        check(t['proof']==p,'proof')
        contents='x y events proof'
    else:
        check(len(t['orders'])==32,'orders')
        for i,record in enumerate(t['orders']):
            if b in ('ent','disagree'):
                v=record['plan']
                check(v['order']==x[i] and v['prefix']==a.sha([x[:i],y[:i]]),'plan')
            else:
                v=[x[:i],y[:i],x[i]]
            check(record['reply']==a.sha(y[i]) and record['commit']==a.sha(v),'commit')
        contents='x y orders sha prices'
    if r is not None:
        a.fee(r['cost'])
        check(r['sha']==t['sha'] and r['actions']==0 and
              r['seal']==a.sha({k:t[k] for k in contents.split()}),'replay')
    spec,sign=a.target(t['g'],t['k'])
    check(np.array_equal((a.marks(spec,x)^bool(sign)),y),'paid answers')
    if constructed:
        check(policy.equivalent(constructed,spec) and p['flip']==sign,'identification')
    return constructed


def medoid(specs):
    votes=[a.marks(s,PANEL) for s in specs]
    errors=[sum(int(np.count_nonzero(z!=q)) for q in votes) for z in votes]
    winner=errors.index(min(errors))
    return dict(errors=errors,j=winner)


def decode(q,flat):
    if flat:
        return (q,)
    return (q>>36,*(int(i,16) for i in f'{q%(1<<36):09x}'))


def offers(x,y,r):
    check(r['prefix']==a.sha([x,y]) and r['flip']==y[0][0],'prefix')
    for k in ['all','scan','collect','compare']:
        a.fee(r[k])
    z=np.asarray(y)^r['flip']
    columns=[int(np.count_nonzero(a.marks((j,),x)!=z)) for j in range(12)]
    fit=[j for j,c in enumerate(columns) if not c]
    check(r['columns']==columns and r['static']==fit,'column fit')
    h=r['by_end']
    ids=r['ids']
    minimum=r['minimum']
    n=r['n']
    check(len(h)==24 and min(h)>=0 and r['counts']==[sum(h[:12]),sum(h[12:])]
          and n>0 and n==len(fit)+sum(h) and r['complete']==(n<=262144)
          and len(ids)==min(5,n) and sorted(set(ids))==ids and minimum<=ids[0],'support metadata')
    if fit:
        check(not sum(h) and minimum==fit[0] and
              ids==[fit[(2*j+1)*n//(2*len(ids))] for j in range(len(ids))],'static committee')
    if n<=5 or fit:
        check(minimum==ids[0] and r['seal']==a.sha(np.array(fit or ids,dtype='<u8').tobytes()),'seal')
    leader,*members=[decode(v,bool(fit)) for v in [minimum,*ids]]
    for s in [leader,*members]:
        check(np.array_equal(a.marks(s,x),z),'compatibility')
        if len(s)>1:
            check(h[12*s[0]+s[-1]]>0,'empty bin')
    md=medoid(members)
    check(md==r['medoid'],'synthetic medoid')
    n=len(x)
    rng=np.random.default_rng(42103+n)
    draw=(int(rng.integers(2)),*rng.permutation(12)[:9].tolist())
    best=min(range(12),key=lambda i:min(columns[i],8*n-columns[i]))
    return dict(first=[leader],vote=members,medoid=[members[md['j']]],
                start=[(0,)],random=[draw],static=[(best,)])


def dominates(larger,smaller):
    return all(larger[k]+1e-9>=v for k,v in smaller.items())


def release_cost(name,v,r):
    a.fee(v['cost'])
    if r is None:
        return
    m=name.split('-')[0]
    components=[]
    if m in METHODS[:3]:
        components.append(r['scan'])
    if m in ('vote','medoid'):
        components.append(r['collect'])
    if m=='medoid':
        components.append(r['compare'])
    bill=a.total(*components,v['release'])
    check(dominates(r['all'],v['cost']),'enclosing time')
    if m in ('vote','medoid','start'):
        check(v['cost']==bill,'cost addition')
    else:
        check(dominates(v['cost'],bill),'missing component')


def measure(z,y):
    err=z!=y
    return dict(prediction=a.sha(z.astype('u1').tobytes()),
                fp=int((err&z.astype(bool)).sum()),fn=int((err&y).sum()),
                uniform=int(err[:64].sum()),persistent=int(err[64:].sum()),equal=int((~err).sum()))


def case(t,f,judge,goal,truth,built,stats,scores):
    x,y=t['x'],t['y']
    check(t['sha']==f['sha']==judge['sha'] and set(f['logs'])=={'16','32'},'link')
    a.fee(judge['cost'])
    specs={}
    for n,suffix in [(16,''),(32,'-cold')]:
        for name,s in offers(x[:n],y[:n],f['logs'][str(n)]).items():
            specs[name+suffix]=s
    check(f['arms'].keys()==specs.keys(),'releases')
    extra={'oracle':[a.target(t['g'],t['k'])[0]]}
    if built:
        extra['constructed-cold']=[built]
    check(judge['extras'].keys()==extra.keys(),'references')
    specs.update(extra)
    check(judge['arms'].keys()==specs.keys(),'grade coverage')
    cache={}
    stats['max_acquisition_cpu']=max(stats['max_acquisition_cpu'],t['cost']['cpu'])
    stats['max_acquisition_kib']=max(stats['max_acquisition_kib'],t['cost']['kib'])
    for name,v in {**f['arms'],**judge['extras']}.items():
        cold=name.endswith('-cold')
        size=32 if cold else 16
        release_cost(name,v,None if name in extra else f['logs'][str(size)])
        components=specs[name]
        trees=list(map(a.tree,components))
        ast=['vote',*trees] if name.split('-')[0]=='vote' else trees[0]
        program=a.program(v,ast)
        for field in ('nodes','units','size','cells'):
            stats['max_'+field]=max(stats['max_'+field],v[field])
        stats['programs']+=1
        if v['sha'] not in cache:
            # Every distinct byte string within this case is run on all paid and goal orders.
            train=a.execute(program,x)
            future=a.execute(program,goal['x'])
            check(np.array_equal(train,a.committee(components,x)) and
                  np.array_equal(future,a.committee(components,goal['x'])),'VM execution')
            cache[v['sha']]=train,future,judge['arms'][name][str(size)]['test']
            stats['distinct_per_case_sum']+=1
        train,future,fee=cache[v['sha']]
        check(v['head']==a.readout(train[:size],y[:size]),'initial head')
        if name in extra or name.split('-')[0] in METHODS[:3]:
            check(v['head']['errors']==0 and v['head']['flip']==y[0][0],'fit')
        grades=judge['arms'][name]
        check(set(grades)==({'32'} if cold else {'16','32'}),'grade slots')
        for stamp,record in grades.items():
            n=int(stamp)
            head=a.readout(train[:n],y[:n])
            a.fee(fee)
            a.fee(record['readout'])
            costs=v['cost'] if n==size else a.total(v['cost'],record['readout'])
            ok=a.fee(t['cost'],10) and a.fee(costs,5)
            stats['max_cpu']=max(stats['max_cpu'],costs['cpu'])
            stats['max_kib']=max(stats['max_kib'],costs['kib'])
            allmarks=measure(future^head['flip'],truth)
            expected=dict(allmarks,head=head,test=fee,charge=costs,artifact=v['sha'],
                          readout=record['readout'],ok=ok,q=allmarks['equal']/3072 if ok else 0)
            check(record==expected,('grade',name,n))
            if name in extra:
                check(allmarks['equal']==3072,'oracle')
            stats['grades']+=1
            stats['late']+=int(not ok)
            stats['flips_changed']+=int(head['flip']!=v['head']['flip'])
            if name.split('-')[0] in METHODS[:3]:
                stage='cold' if cold else 'frozen' if n==32 else 'initial'
                arm=name.split('-')[0]
                bucket=t['k'] if t['k'] in a.LAWS[3:] else 'controls'
                delta=scores.setdefault(bucket,{}).setdefault(arm,{}).setdefault(stage,0)
                scores[bucket][arm][stage]=delta+3072-allmarks['equal']


def audit(root):
    future=a.load(root,'goals')
    labels=list(map(a.goals,future))
    stats=Counter()
    proof={}
    schedules={}
    for b in BUYERS:
        tapes=a.load(root,'tapes-'+b)
        fits=a.load(root,'fit-'+b)
        grades=a.load(root,'grade-'+b)
        replay=a.load(root,'check-'+b) if b in BUYERS[3:] else [None]*40
        scores={}
        for t,f,j,r,goal,truth in zip(tapes,fits,grades,replay,future,labels,strict=True):
            try:
                built=purchases(b,t,r)
                case(t,f,j,goal,truth,built,stats,scores)
            except Exception as e:
                raise ValueError((b,t['g'],t['k'])) from e
            if built:
                proof.setdefault(t['k'],[]).append(t['proof']['solved'])
                stats['swapped_blocks']+=int(built!=a.target(t['g'],t['k'])[0])
            if r:
                stats['replay_seals']+=1
            stats['tapes']+=1
            stats['orders']+=len(t['x'])
            stats['actions']+=t['prices']['32']['actions']
            stats['paid_bits']+=t['prices']['32']['replies']
        schedules[b]=scores
    return dict(summary=dict(stats),adaptive_solved=proof,coverage=policy.finite(),
                misses=schedules)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    print(json.dumps(audit(p.parse_args().root),indent=2,sort_keys=True))
