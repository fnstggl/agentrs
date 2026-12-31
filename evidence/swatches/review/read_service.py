"""Recreate public-state checkpoints, cache accounting and cumulative questions."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse
import numpy as np
if __package__:
    from . import read_deploy as d
else:
    import read_deploy as d
a,m=d.a,d.m
check=m.check
METHODS={k:(4,8,16,24,32) for k in ('fresh','cache','increment')}
METHODS.update(early=(0,1,2),final=(32,))


def bill(n,tests):
    return dict(orders=n,moves=34*n,readings=32*n,star_tests=tests)


def decision(t,n,key,replayed,detail,state,memo):
    if n<16:
        if key=='early':
            return [0,[]],{},{}
        loss=d.losses(np.asarray(t['x'][:n]),np.asarray(t['y'][:n]))
        return [int(np.argmin(loss)),[]],dict(errors=loss),{}
    spec,record=replayed[n]
    seen=state.get('n',0)
    prefix=detail['counts'].get(seen,0)
    paid=bill(n-seen,detail['counts'][n]-prefix)
    updated={}
    if spec[0]<2:
        # The early return at six orders snapshots the work inside the
        # decoder. The charged field also includes the subsequent padding.
        log=dict(complete=True,work=bill(6,63))
    else:
        paid['matching_steps']=record['work']['matching_steps']
        log=dict(record,work=paid)
        depth=state.get('depth',0)
        # The plan for the next complete level is assembled even at the
        # order-24 boundary. Count all 42 lookups before the stop signal.
        stop={16:2,24:5,32:7}[n]
        for layer in detail['cache'][depth:stop]:
            memo.update(layer)
        if key=='increment':
            updated=detail['states'][15 if n==16 else 24]
    visits=sum(memo.values())
    count=len(memo)
    log.update(charged=paid,first=seen+1,memo=[visits-count,count,None,count])
    return spec,log,updated


def run(root):
    sources=[m.read(root,s) for s in ('buy-active','fit-active','service','grade-service')]
    stats=Counter()
    totals=defaultdict(Counter)
    partial=[]
    for t,base,record,rows in zip(*sources,strict=True):
        spec,h=d.o.verify(t,stats)
        goal=m.goals(t['g'])
        actual=m.simulate(spec,goal)^h
        check(t['sha']==base['sha']==rows['sha']==record['sha'] and
              rows['arms'].keys()==record['methods'].keys()==METHODS.keys(),'links')
        trace={}
        replayed,orders=a.replay(t,trace)
        cache={}
        parity={}
        for method,points in METHODS.items():
            state={}
            starts=[]
            heads=[]
            memo=Counter()
            calls=record['methods'][method]
            grades=rows['arms'][method]
            check(calls.keys()==grades.keys()==set(map(str,points)),'deadlines')
            for n in points:
                if method in ('fresh','final'):
                    memo.clear()
                issue,row=calls[str(n)],grades[str(n)]
                wanted,log,next_state=decision(t,n,method,replayed,trace,state,memo)
                check(issue['prefix']==m.sig([t['x'][:n],t['y'][:n]]) and
                      issue['spec']==wanted and m.pack(issue['work'])==m.pack(log),
                      ('decision',method,n,t['g'],t['k']))
                check(issue['pre']==m.sig(state) and issue['post']==m.sig(next_state)
                      and issue['state']==next_state and len(m.pack(next_state))==issue['storage'],
                      'state transport')
                old=state.get('n',0)
                state=next_state
                starts.append(issue['build'])
                check(m.total(*starts)==issue['cost'] and row['moves']==34*n and
                      m.total(issue['cost'],*heads,row['fee'])==row['cumulative'],'cumulative bill')
                check(parity.setdefault(n,issue['raw'])==issue['raw'],'matched service')
                if n in (16,32):
                    field='challenge'+('-cold' if n==32 else '')
                    check(base['arms'][field]['raw']==issue['raw'],'panel parity')
                paid,f=d.lookup(t,issue,goal,cache,stats)
                outcomes=d.grade(t,n,issue,row,paid,f,actual,stats,prior=heads)
                if n>=16:
                    check(outcomes[4]==0,'inconsistent completion')
                if n==32:
                    check(m.witness(wanted,spec) is None,'complete behavior')
                heads.append(row['fee'])
                stats.update(releases=1)
                data=totals[method+'/'+str(n)]
                changed=int(spec[0]>=2)
                data.update(cpu=row['cumulative']['cpu'],hits=outcomes[0],paid_errors=outcomes[4],
                    changed_hits=changed*outcomes[0],mismatches=int(outcomes[4]>0),
                    changed_mismatches=changed*int(outcomes[4]>0),consulted=n-old,
                    anchor_hits=int(spec[0]==2)*outcomes[0],consensus_hits=int(spec[0]==3)*outcomes[0])
                data['max_storage']=max(issue['storage'],data['max_storage'])
                data['max_cache']=max(len(memo),data['max_cache'])
                if n>=16:
                    data.update(lookup_hits=log['memo'][0],lookup_misses=log['memo'][1],
                                matching=log['charged'].get('matching_steps',0))
        if orders:
            partial.append([t['g'],t['k'],*[orders[j][1] for j in (0,1,2)]])
    return dict(stats=stats,totals=totals,compatible=partial)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    print(m.pack(run(ap.parse_args().root)).decode())
