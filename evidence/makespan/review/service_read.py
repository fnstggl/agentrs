"""Check conditional assignment reconstruction, service state, work, grade and costs."""
from collections import Counter
from pathlib import Path
import json
import sys
import numpy as np
if __package__:
    from . import calendar_read as m,incidence as f,stages as batch
else:
    import calendar_read as m,incidence as f,stages as batch

ARMS=['live','reset','one','single']
NAMES=['tapes','challenge','service','grade-service']
check=m.check


def counterfactual(lib,calls,row):

    # Evaluate after selection. A genie gives the first 22 type
    # assignments, law, exact billing coefficients and clean paid ticks.
    k,g=row['k'],row['g']
    if k not in m.LAWS[3:]:
        return None
    s=m.world(g,k)
    x=row['data']['x']
    goals=m.goals(g)
    check(all((t>>3)<22 for w in x[:16] for t in w) and s['unit']>.90,'untouched')
    assignments=np.tile(np.array([8*a+b for a,b in s['v']],np.uint8),(3136,1))
    pairs=np.array([8*a+b for a in range(8) for b in range(8) if a!=b],np.uint8)
    assignments[:,22]=np.repeat(pairs,56)
    assignments[:,23]=np.tile(pairs,56)
    z=batch.table(lib,assignments,x+goals,k)
    actual=np.array(m.counts(s,x+goals))
    out={}
    for n in (16,32):
        check(calls[n]['decoded']==actual[:n].tolist(),'tick history')
        keep=(z[:n]==actual[:n,None]).all(0)
        size=int(keep.sum())
        subset=z[32:,keep]
        check(size>0 and (subset==actual[32:,None]).all(0).any(),'reference')
        modes=[int(np.bincount(d).max()) for d in subset]
        check(n!=16 or size==3136,'unexpected filtering')
        check(n!=32 or (calls[n]['canonical']==1 and min(modes)==size),'cold unresolved')
        out[n]=dict(worlds=size,canonical=calls[n]['canonical'],full_labels=calls[n]['worlds'],
                    count=sum(modes),denominator=128*size,mode_sha=m.sha(modes),
                    ambiguous=sum(p<size for p in modes))
        if n==16:
            goal,alternative=np.argwhere(subset!=actual[32:,None])[0]
            change=[list(divmod(int(z),8)) for z in assignments[alternative,22:]]
            alt=dict(s,v=s['v'][:22]+change)
            check(m.counts(alt,x[:16])==actual[:16].tolist() and
                  m.counts(alt,[goals[goal]])==[subset[goal,alternative]],'witness')
            out[n]['witness']=dict(goal=int(goal),last_two=change,
                          ticks=[int(actual[32+goal]),int(subset[goal,alternative])])
    return dict(g=g,k=k,caps=out)


def decision(q,x,y,goal,target):
    spec=q['spec']
    raw=m.build(spec)
    z,c=m.execute(raw,x+goal)
    check(z==m.counts(spec,x+goal),'vm semantics')
    n=len(y)
    h=f.fit_line(z[:n],y)
    pred=h[0]+np.array(z[32:])*h[1]
    residual=np.abs(pred-target)
    grade=dict(sha=m.sha(raw),head=h,pred=pred.tolist(),hits=int((residual<=.45).sum()),
               absolute=float(sum(residual)),values=z[:n]+z[32:])
    delta=m.assess(grade,grade['sha'],z,y,target)
    info=dict(**spec,**q['state'],sha=grade['sha'],bytes=c['bytes'],head=h,prefix=m.sha([x[:n],y]))
    return info,grade['hits'],m.sha(grade),delta


def case(lib,tape,fit,svc,grade):
    x,y=m.evidence(tape,'challenge')
    calls=f.challenge(lib,tape,fit)
    j=(tape['g']+m.LAWS.index(tape['k']))%4
    check(svc['order']==ARMS[j:]+ARMS[:j] and set(svc['services'])==set(grade['results'])==set(ARMS),
          'schedule')
    s=m.world(tape['g'],tape['k'])
    goals=m.goals(tape['g'])
    expected=m.price(s,m.counts(s,goals))
    peak=[]
    for n,q in calls.items():
        info,hits,sha,delta=decision(q,x,y[:n],goals,expected)
        peak.append(delta)
        for arm,a in svc['services'].items():
            stream=arm in ('live','reset')
            carry=arm in ('live','single')
            eligible=m.allowed(a['cost'],60 if stream else 15) and m.allowed(tape['cost'])
            keys=set(map(str,f.LIMITS)) if stream else {'32'}
            check(a['eligible'] is eligible and keys==set(a['decisions'])==set(grade['results'][arm]),
                  'eligibility or coverage')
            if str(n) not in keys:
                continue
            record=a['decisions'][str(n)]
            price=record['counts']
            read={k:v for k,v in record.items() if k!='counts'}
            want=dict(info,resume=(n//2 if arm=='live' and n>4 and q['state']['channels'] else 0))
            if not carry:
                want['stored']=0
            check(read==want,'state digest or forecast')
            check(Counter(price)==q['reuse' if arm=='live' else 'full'],'work')
            check(grade['results'][arm][str(n)]==dict(sha=sha,hits=hits,credit=hits if eligible else 0),
                  'service score')
    m.allowed(grade['cost'],float('inf'))
    return counterfactual(lib,calls,tape),peak


def read(folder,lib):
    a,b,c,d=[m.archive(folder,stage,'challenge') for stage in NAMES]
    references=json.loads((folder/'cache_results.json').read_bytes())
    inputs={stage:m.sha((folder/f'{stage}-challenge.json.gz').read_bytes()) for stage in NAMES}
    check(inputs==references['archives'] and m.timing(d)==references['judge'] and
          references['learned_retention']=='NOT_TESTED','references')
    extra=[]
    errs=[]
    for q in zip(a,b,c,d,strict=True):
        info,stats=case(lib,*q)
        if info:
            extra.append(info)
        errs.extend(stats)
    ledger={}
    for arm in ARMS:
        times=f.LIMITS if arm in ('live','reset') else (32,)
        jobs=[r['services'][arm] for r in c]
        calls=[call for job in jobs for call in job['decisions'].values()]
        counts=Counter()
        for call in calls:
            counts.update(call['counts'])
        good={k:[[z['results'][arm][str(n)]['credit'] for z in d if z['k']==k]
               for n in times] for k in m.LAWS}
        selected=references['service'][arm]['counters']
        summed=dict(**m.timing(jobs),by_group=good,hits={k:list(map(sum,v)) for k,v in good.items()},
                    calls=len(calls),max_storage=max(r['stored'] for r in calls),
                    peak_tables=max(r['retained'] for r in calls),
                    bytes_emitted=sum(r['bytes'] for r in calls),
                    counters={k:counts[k] for k in selected},
                    cpu_by_group=[sum(j['cost']['cpu'] for j in jobs[i:i+5]) for i in range(0,40,5)],
                    forfeits=sum(not v['eligible'] for v in jobs))
        check(summed==references['service'][arm],'operational summary')
        summed.pop('by_group')
        ledger[arm]=summed
    for left,right in [('live','reset'),('single','one')]:
        x,y=ledger[left],ledger[right]
        diff=[1-u/v for u,v in zip(x['cpu_by_group'],y['cpu_by_group'])]
        saving=1-x['cpu']/y['cpu']
        check(references['reduction'][left]==dict(reference=right,saving=saving,by_group=diff),
              'cpu saving')
        x.update(saving=saving,groups_over_twenty_percent=sum(q>=.2 for q in diff))
    bounds={k:[sum(r['caps'][n]['count']/r['caps'][n]['denominator']
                for r in extra if r['k']==k)/8 for n in (16,32)] for k in m.LAWS[3:]}
    z=np.array(errs)
    return dict(archives=inputs,ledger=ledger,conditional=extra,mean_conditional=bounds,
                max_head=float(z[:,0].max()),max_pred=float(z[:,1].max()),min_margin=float(z[:,2].min()))


if __name__=='__main__':
    lib=batch.open_library(sys.argv[1])
    root=Path(sys.argv[2]) if len(sys.argv)>2 else Path('makespan')
    print(m.canonical(read(root,lib)).decode())
