"""Audit cumulative service histories on the paid Adapt archive."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse
import numpy as np
if __package__:
    from . import residency_read as r
else:
    import residency_read as r
m=r.m
center=r.center
check=m.check
MODES=('early','final','erase','retain','incremental','cache','fresh')
ISSUE=('bytes','cells','charge','nodes','raw','sha','spec')


def decision(x,y,method,prior,a,stats):
    n=len(x)
    detail=a['detail']
    mode,w=a['spec']
    lag=center.lags(x,y)
    if method=='early' or min(lag)==0:
        check(a['spec']==[int(np.argmin(lag)),[]] and detail['errors']==lag,'lag first')
        return {}
    sets=center.viable(x,y)
    check(mode in sets,'evidence eligibility')
    if method in ('fresh','final'):
        center.audit_fit(x,y,dict(work=detail,spec=a['spec']),'center',stats)
        return {}
    if method=='cache' and prior:
        old=prior['issue']
        spans,v=r.consistency(old['spec'],x,y,y[0][0])
        if v and old['spec'][0] in sets:
            check(detail=={'cached':True} and all(a[k]==old[k] for k in ISSUE),'cache')
            stats['cached']+=1
            return prior
    scores={}
    for i,checks in sets.items():
        previous=prior.get('weights') if method=='retain' and prior.get('mode')==i else None
        scores[i],proposal,log=center.ensemble(checks,n,16,4,previous)
        if method=='cache' and prior and prior['issue']['spec'][0]==i:
            log['calls']+=1  # failed cache validation also counts
        check(detail[str(i)]==log and (i!=mode or proposal==w),('reduced medoid',method,n))
        stats.update(searches=1,proposals=log['calls'])
    check(mode==min(scores,key=scores.get),'winning mode')
    if method=='retain':
        return dict(mode=mode,weights=w)
    if method=='incremental':
        return dict(n=n,sets={str(i):z for i,z in sets.items()})
    if method=='cache':
        return dict(issue={key:a[key] for key in ISSUE})
    return {}


def report(root):
    files=[m.read(root,name) for name in ('buy-adapt','fit-adapt','service','grade-service')]
    stats=Counter()
    records=defaultdict(list)
    status=Counter()
    for t,fit,s,g in zip(*files,strict=True):
        spec,h,_=r.validate(t,stats)
        check(t['sha']==fit['sha']==s['sha']==g['sha'] and
              set(s['methods'])==set(g['arms'])==set(MODES),'service linkage')
        x,y=t['x'],t['y']
        goal=m.goals(t['g'])
        gold=m.forecast(spec,goal,h)
        memo={}
        for method in MODES:
            steps={'early':(0,1,2),'final':(32,)}.get(method,(4,8,16,32))
            outputs=s['methods'][method]
            grades=g['arms'][method]
            check(set(outputs)==set(grades)==set(map(str,steps)),'requests')
            build=[]
            fees=[]
            prior={}
            passed=[]
            for n in steps:
                k=str(n)
                a=outputs[k]
                row=grades[k]
                check(a['prefix']==m.digest([x[:n],y[:n]]) and a['pre']==m.digest(prior),'prefix')
                prior=decision(x[:n],y[:n],method,prior,a,stats)
                check(a['post']==m.digest(prior) and a['storage']==len(m.canonical(prior)),'state')
                if method=='incremental':
                    check(a['raw']==s['methods']['erase'][k]['raw'],'constraint parity')
                if method=='final' or (method=='fresh' and n in (16,32)):
                    check(a['raw']==fit['arms']['center'+('-cold' if n==32 else '')]['raw'],'cold parity')
                build.append(a['build'])
                price=m.total(*build)
                cost=m.total(price,*fees,row['fee'])
                check(a['cost']==price and row['cumulative']==cost and row['moves']==n*18 and
                      row['ok']==(t['ok'] and m.eligible(cost)),'charge')
                if a['sha'] not in memo:
                    memo[a['sha']]=(a,r.replay(a,x,goal,stats))
                ref,(paid,f)=memo[a['sha']]
                check(all(ref[v]==a[v] for v in ISSUE),'duplication')
                value=r.score(t,dict(a,cost=m.total(price,*fees)),row,n,paid,f,gold,stats)
                fees.append(row['fee'])
                passed.append(value[5])
                records[method,k,t['k']].append([value[0],cost['cpu'],a['storage'],value[5]])
            status[method]+=int(all(passed))
    result={}
    summary={}
    for (method,n,law),items in records.items():
        check(len(items)==8,'support')
        loss,cpu,storage,passing=zip(*items)
        result.setdefault(method,{}).setdefault(n,{})[law]=dict(loss=loss,cpu=cpu,
            met=sum(passing),peak_bytes=max(storage),q=1-sum(loss)/(8*3*8192))
    for method,schedule in result.items():
        last=schedule['2' if method=='early' else '32']
        summary[method]=dict(met_every=status[method],cumulative=sum(sum(v['cpu']) for v in last.values()))
    return dict(stats=stats,summary=summary,details=result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    print(m.canonical(report(p.parse_args().root)).decode())
