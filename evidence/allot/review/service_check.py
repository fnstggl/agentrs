"""Replay the nine repeated-service schedules and their recorded endpoint costs."""
from collections import Counter,defaultdict
from itertools import product
import math
from pathlib import Path
import sys

import numpy as np

from allot.review import check_policy,check_profiles
if __package__:
    from . import field_check as d
else:
    import field_check as d

r,check,sha,plain=d.records,d.check,d.sha,d.plain
METHODS=('retain','ablate','full','fast','carry','plain','ridge','final','final_empty')
SWEEPS=dict(zip(METHODS,(3,3,6,1,1,3,0,3,3),strict=True))
STORE={'retain','carry','plain','ridge','final'}
STATIC=[(0,0),*product(range(1,8),repeat=2)]
DEADLINES=[4,8,16,32]


def guard(x,y):
    table=check_policy.static(x)
    score=check_profiles.score(y,table)
    # Recheck all 50 candidates, including first tie. All coincident tapes
    # at a given prefix have identical profiled costs.
    limit=1.5 if len(y)<=16 else 2.5
    if score[0]<=limit:
        return dict(kind='Aligned' if y[0]>=0 else 'Reverse',v=r.LOW)
    j=1+int(np.argmin(score[1:]))
    if score[j]<=limit:
        return dict(kind='Binding',v=np.eye(8,dtype=int)[list(STATIC[j])].tolist())
    return None


def ridge(z,p,previous):
    x=z[0].numpy().astype(float).reshape(-1,16)/4
    target=(2*(p[0].numpy()@d.normal_inputs.FLAGS.astype(np.int16))-1).ravel().astype(float)
    if previous is not None:
        saved=np.frombuffer(previous,dtype='<f8')
        old=saved[272:]
        gram=saved[:256].reshape(16,16)
        rhs=saved[256:272]
    else:
        old=np.empty(0)
        gram=np.eye(16)
        rhs=np.zeros(16)
    drows=x[len(old):]
    delta=target.copy()
    delta[:len(old)]-=old
    lhs=gram+drows.T@drows
    rhs=rhs+x.T@delta
    full=np.eye(16)+x.T@x
    full_y=x.T@target
    check(np.array_equal(lhs,full) and np.max(abs(rhs-full_y))<1.e-10,'ridge correction')
    point=d.integer(np.linalg.solve(lhs,rhs))
    check(point==d.integer(np.linalg.solve(full,full_y)),'ridge cold equivalence')
    return point,b''.join(a.astype('<f8').tobytes() for a in (lhs,rhs,target))


def path(net,x,y):
    sample={}
    for n in DEADLINES:
        sample[n]=(d.source(x[:n],y[:n]),guard(x[:n],y[:n]))
    results={}
    for name in METHODS:
        previous=None
        last=None
        sweeps=SWEEPS[name]
        answer={}
        sequence=[32] if name.startswith('final') else DEADLINES
        for n in sequence:
            features,base=sample[n]
            rule,z,p=features
            changed=last is not None and last!=rule
            if changed and name!='ridge':
                previous=None
            reused=previous is not None
            if name=='ridge':
                weight,state=ridge(z,p,previous)
            else:
                weight,state=d.infer(net,features,sweeps,name!='plain',previous)
            previous=state if name in STORE else None
            choice=base if base else d.selected(rule,weight)
            answer[n]=dict(model=choice,x_sha=sha([x[:n],y[:n]]),rule=rule,changed=changed,
                           steps=sweeps,reuse=reused,stored=len(previous) if previous else 0,
                           state=sha(previous) if previous else None)
            last=rule
        results[name]=answer
    return results


def verify(net,tape,service,judgement,idx):
    x,y=r.evidence(tape,'challenge')
    g,k=tape['g'],tape['k']
    i=idx%len(METHODS)
    check(tuple(service['order'])==METHODS[i:]+METHODS[:i],'rotated execution')
    check((service['setup'] is not None)==(idx==0),'setup placement')
    if idx==0:
        check(r.allowed(service['setup'],float('inf')),'setup profile')
    check(set(service['services'])==set(judgement['decisions'])==set(METHODS),'methods')
    check(r.allowed(judgement['cost'],float('inf')),'readout profile')
    predictions=path(net,x,y)
    words=r.goals(g)
    true=r.site(g,k)
    target=r.clean(true,r.direct(k,true['v'],words))
    vm=d.Machine(x+words)
    report={}
    requests=0
    for name,series in predictions.items():
        log=service['services'][name]
        scored=judgement['decisions'][name]
        check(set(log['decisions'])==set(scored)==set(map(str,series)),'requested cutoffs')
        ok=r.allowed(log['cost'],15 if len(series)==1 else 30)
        check(ok is log['eligible'],'service eligibility')
        ok=ok and r.allowed(tape['cost'],30)
        rows=[]
        requests+=len(series)
        for n,expected in series.items():
            a=log['decisions'][str(n)]
            check({k:a[k] for k in expected}==expected,
                  (g,k,name,n,[q for q in expected if a[q]!=expected[q]]))
            graph,length,counts=vm.evaluate(expected['model'])
            grade=d.grade(graph,counts[:n]+counts[32:],y[:n],target)
            check(a==dict(expected,head=grade['head'],sha=graph,bytes=length),'model, head, byte lock')
            result=dict(sha=sha(grade),absolute=grade['absolute'],hits=grade['hits'],
                        credit=grade['hits'] if ok else 0)
            check(scored[str(n)]==result,('grade',g,k,name,n))
            active=expected['model']['kind']=='induced'
            rows.append(dict(hits=result['credit'],stored=expected['stored'],steps=expected['steps'],
                             reused=expected['reuse'],active=active,changed=expected['changed'],
                             digest=graph,miss=not ok))
        report[name]=rows
    check(judgement['decisions']['final']==judgement['decisions']['final_empty'],'single call')
    for first,second in [('retain','ablate'),('carry','fast')]:
        for j,a in enumerate(report[first]):
            b=report[second][j]
            if not a['reused']:
                check(a['digest']==b['digest'] and a['hits']==b['hits'],'fresh match')
    return report,len(vm.seen),requests


def summarize(blocks):
    hits=[[e['hits'] for e in row] for row in blocks]
    allrows=sum(blocks,[])
    return dict(hits=np.sum(hits,axis=0).tolist(),groups=hits,total_calls=len(allrows),
                reused=sum(e['reused'] for e in allrows),
                rule_changes=sum(e['changed'] for e in allrows),
                sweeps=sum(e['steps'] for e in allrows),forfeit=sum(e['miss'] for e in allrows),
                used=sum(e['active'] for e in allrows),
                used_reuse=sum(e['reused'] and e['active'] for e in allrows),
                max_bytes=max(e['stored'] for e in allrows),
                bytes_written=sum(e['stored'] for e in allrows))


def audit(root,net):
    archives=[r.archive(root,k,'challenge') for k in ('tapes','service','grade-service')]
    totals=Counter()
    paid={str(n):Counter() for n in DEADLINES}
    costs=defaultdict(list)
    rows={k:[] for k in r.LAWS}
    for i,(t,s,z) in enumerate(zip(*archives,strict=True)):
        q,count,requests=verify(net,t,s,z,i)
        totals.update(cases=1,programs=count,terminal_counts=160*count,calls=requests,goals=requests*128)
        for n in DEADLINES:
            paid[str(n)].update(r.tariff(t['data']['x'][:n]))
        costs['acquisition'].append(t['cost'])
        costs['readout'].append(z['cost'])
        rows[t['k']].append(q)
        for name,entry in s['services'].items():
            costs[name].append(entry['cost'])
    result={}
    for name in METHODS:
        by_kind={k:summarize([reports[name] for reports in row]) for k,row in rows.items()}
        gap={}
        for k,row in rows.items():
            a=np.array([list(map(lambda x:x['hits'],u[name])) for u in row])
            b=np.array([[w['hits'] for w in u['full']] for u in row])
            if name.startswith('final'):
                b=b[:,[-1]]
            gap[k]=(a-b).sum(0).tolist()
        minimum=min(min(v) for v in gap.values())
        allrows=[entry[name] for entries in rows.values() for entry in entries]
        total=summarize(allrows)
        total.pop('groups')
        result[name]=dict(calls=total,by_law=by_kind,gap_to_full=gap,worst_gap=minimum,
                          comparable=(100*minimum>-2*1024))
    pair={}
    for left,right in [('retain','ablate'),('carry','fast')]:
        a=[entry for v in rows.values() for entry in v]
        pair[left]=dict(rebuilt=right,
            graph_changes=sum(m['digest']!=n['digest'] for z in a for m,n in zip(z[left],z[right])),
            hit_changes=sum(m['hits']!=n['hits'] for z in a for m,n in zip(z[left],z[right])),
            difference={k:[u-v for u,v in zip(result[left]['by_law'][k]['hits'],
                                               result[right]['by_law'][k]['hits'])] for k in r.LAWS})
    budgets={k:d.times(v) for k,v in costs.items()}
    comp=[]
    for name in METHODS:
        if not name.startswith('final') and name!='retain':
            first=np.array([c['cpu'] for c in costs['retain']]).reshape(8,5)
            other=np.array([c['cpu'] for c in costs[name]]).reshape(8,5)
            cmp=dict(name=name,aggregate=1-float(first.sum()/other.sum()),
                     savings_per_group=(1-first.sum(axis=1)/other.sum(axis=1)).tolist())
            comp.append(cmp)
    m=5*(3*math.comb(7,2)+math.comb(9,2))
    return dict(comparisons=m,radius=math.sqrt(2*math.log(40*m)/8),
                archives=list(map(sha,archives)),checks=totals,paid=paid,summary=result,pairs=pair,
                costs=budgets,savings=comp,setup=archives[1][0]['setup'])


if __name__=='__main__':
    paths=list(map(Path,sys.argv[1:]))
    print(plain(audit(paths[0],d.load(*paths))).decode())
