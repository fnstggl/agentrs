"""Recheck the extra sign-moment estimator on the five archived surveys."""
from collections import defaultdict,Counter
from pathlib import Path
import argparse
import math
import numpy as np
if __package__:
    from . import read_deploy as d, read_survey as u, survey_math as a
else:
    import read_deploy as d, read_survey as u, survey_math as a


def branching(components,n,passes):
    width=min(128,max(4,700000000//n**3)) if passes else 0
    active=1
    created=omitted=pruned=0
    for i in range(components):
        offered=active if i==0 else 2*active
        created+=offered
        active=min(offered,width)
        omitted+=offered-active
        pruned+=int(active<offered)
    return dict(width=width,branch_calculations=passes*created,
                omitted_branches=passes*omitted,prunings=passes*pruned)


def replay(root,b,goals):
    tapes=u.archive(root,'tapes-'+b)
    fits=u.archive(root,'phase-'+b)
    other=u.archive(root,'rival-'+b)
    grades=u.archive(root,'grade-phase-'+b)
    stats=Counter()
    totals=defaultdict(lambda:defaultdict(Counter))
    for t,g,f,z,previous in zip(tapes,goals,fits,grades,other,strict=True):
        x,y=t['x'],t['y']
        a.check(a.sha([x,y])==t['sha']==f['sha']==z['sha']==previous['sha'],'tape')
        a.check(set(f['log'])=={'16','32'} and set(f['arms'])==set(z['arms'])=={'phase','phase-cold'},'arms')
        runs={}
        for n,label in ((16,'phase'),(32,'phase-cold')):
            log=f['log'][str(n)]
            a.check(log['prefix']==a.sha([x[:n],y[:n]]),'prefix')
            diag=log['phase']
            states,simple=u.rival_support(x[:n],y[:n],diag)
            arm=f['arms'][label]
            spec=arm['spec']
            eligible=d.verify_payload(arm,label) and u.cost(t['cost'],10)
            stats['eligible']+=eligible
            if simple:
                a.check(spec==simple[0],'tie')
            else:
                mode=max(states,key=lambda name:diag[name+'_log_weight'])
                a.check(spec['kind']==mode,'orientation score')
            h=diag['lag_components']
            rounds=3*len(states) if not simple and (len(states)>1 or h>1) else 0
            expected=branching(h,diag['lag_visited'],rounds)
            a.check(all(diag[k]==q for k,q in expected.items()),'bounded branching')
            a.check(diag['integration_orders']==rounds and math.isclose(diag['mass_sum'],rounds/3),'mass')
            stats['omitted_branches']+=diag['omitted_branches']
            stats['with_pruning']+=int(diag['prunings']>0)
            stats['fallbacks']+=diag['fallback']
            stats['variance_guards']+=diag['variance_guards']
            if not rounds:
                a.check(previous['arms'][label.replace('phase','rival')]['raw']==arm['raw'],'unchanged branch')
                stats['unchanged']+=1
            lock=arm['sha']
            if lock not in runs:
                runs[lock]=d.execution(arm,t,g)
            paid,raw=runs[lock]
            err=int(np.count_nonzero(paid[:n]!=np.abs(y[:n])))
            a.check(err==diag['paid_wrong'],'paid error count')
            stats['paid_misses']+=err
            teacher,_=a.source(t['g'],t['k'])
            wrong=None
            if 'field' in spec and 'field' in teacher:
                m=sum(u!=v for u,v in zip(spec['field'],teacher['field'],strict=True))
                wrong=min(m,576-m)
            caps=(16,32) if n==16 else (32,)
            a.check(set(z['arms'][label])==set(map(str,caps)),'readouts')
            for cap in caps:
                row=z['arms'][label][str(cap)]
                u.cost(row['cost'])
                val=d.metric(paid[:cap],raw,y[:cap],np.asarray(g['y']),eligible)
                expected=dict(val,artifact=lock,cost=row['cost'],wrong=wrong,law=spec['kind']==teacher['kind'])
                a.check(a.canonical(expected)==a.canonical(row),'grade')
                stats['grades']+=1
                totals[t['k']][label+'/'+str(cap)].update({j:val[j] for j in ('hits','iid','persistence','whole')})
        a.check(set(z['execution'])==set(runs),'execution')
        for fee in z['execution'].values():
            u.cost(fee)
    return dict(stats=stats,fits=a.sha(fits),grades=a.sha(grades),totals=a.sha(totals),
                structural={k:{m:v['hits'] for m,v in totals[k].items()} for k in ('Lag','Run')})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args()
    goals=u.read_goals(args.root)
    print(a.canonical({b:replay(args.root,b,goals) for b in u.BUYERS}).decode())
