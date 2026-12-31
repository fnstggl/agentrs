"""Independent checks on projected Phase emissions, comparison terms, and grades."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse
import math
import numpy as np
if __package__:
    from . import survey_math as a, read_survey as u,read_deploy as d, relative_math as r
    from . import read_waypoint as b, waypoint_math as w
else:
    import survey_math as a,read_survey as u,read_deploy as d,relative_math as r
    import read_waypoint as b,waypoint_math as w


def kernel(law):
    # Aggregate changes by a uniformly chosen time index and regime, using
    # displacement symmetry. A half-period displacement occurs twice in the
    # deployed edge list with the same per-site weight.
    probs=Counter()
    for stay in (.25,.8125):
        for step in range(1,25):
            if law=='lag':
                if step==1:
                    probs[1,0]+=1/48
                else:
                    probs[0,0]+=(1-stay)/144
                    probs[2,0]+=stay/48
                    probs[1,1]+=(1-stay)/72
            else:
                for run in range(1,step+1):
                    length=min(run,24-run)
                    probs[length,0]+=stay**(run-1)*(1 if run==step else 1-stay)/48
    a.check(abs(sum(probs.values())-1)<1e-14,'kernel')
    left,right,weight=[],[],[]
    sites=np.arange(576)
    y,x=np.divmod(sites,24)
    for (dx,dy),mass in probs.items():
        if dx==dy==0:
            continue
        for sx,sy in [(dx,dy),(-dy,dx)]:
            other=(y+sy)%24*24+(x+sx)%24
            left.append(sites)
            right.append(other)
            weight.append(np.full(len(sites),mass/1152))
    return tuple(map(np.concatenate,(left,right,weight)))


MOVES={law:kernel(law) for law in ('lag','run')}


def inspect(record,source,x,y,stats):
    data=record['projection']
    old=record['phase']
    spec=source['phase']
    mode=spec['kind']
    posterior,proposed=source['marginal'],source['projected']
    states,simple=u.rival_support(x,y,old)
    if simple:
        a.check(spec==simple[0]==posterior==proposed and not any(data.values()),'compact')
        return
    a.check(mode==max(states,key=lambda k:old[k+'_log_weight']),'orientation selection')
    info,_,group=u.components(x[2:],np.abs(y[2:]),mode)
    seen=group>=0
    a.check(data['known']==seen.sum() and old['samples']==900,'active support')
    phase=np.array(spec['field'])
    a.check(posterior['tau']==r.GEOM,'fixed thresholds')
    for q in (posterior,proposed):
        a.check(set(q)=={'code','values','tau'} and tuple(q['code'])==w.TARGET[mode],'moving reference')
        v=np.array(q['values'])
        a.check(np.array_equal(v[seen],31*(2*phase[seen]-1)) and np.all(abs(v[~seen])<=30),'pinned signs')
    i,j,weights=MOVES[mode]
    within=(group[i]==group[j])&(group[i]>=0)
    # The original phase objective drops same-component interactions, where
    # relative orientation is fixed and the candidate agrees on every sample.
    expected=1+(old['objective']-weights[~within].sum())/2
    a.check(abs(expected-data['phase_q'])<2.e-12,'restored internal objective')
    v=r.predict((i,j),dict(posterior,cut=False,blank=False))
    z=r.predict((i,j),dict(proposed,cut=False,blank=False))
    a.check(int(np.count_nonzero(v!=z))==data['changes_vs_prior'] and
            int(np.count_nonzero(z!=1+(phase[i]!=phase[j])))==data['changes_vs_phase'],'pair shifts')
    a.check(data['geometry_terms']==old['edges']==len(i) and data['sample_products']==len(i)*900,
            'invocations')
    sweeps=data['sweeps']
    a.check(data['starts']==data['scored_starts']==20 and 20<=sweeps<=480,'starts')
    a.check(data['sites']==sweeps*int((~seen).sum()) and data['site_values']==61*data['sites']
            and data['neighbor_visits']==sweeps*(int((~seen[i]).sum())+int((~seen[j]).sum())),'sites')
    a.check(data['threshold_cycles']==sweeps and data['threshold_edges']==len(i)*sweeps and
            data['threshold_values']==7*901*sweeps,'thresholds')
    a.check(0<=data['site_edits']<=data['sites'] and 0<=data['threshold_edits']<=7*sweeps
            and 0<=data['sweep_limits']<=20,'edits')
    a.check(0<=data['constant_q']<=data['unrestricted_q']+1e-10 and
            max(data['phase_q'],data['prior_q'])<=data['projected_q']+1e-10<=data['unrestricted_q']+2e-10
            and data['unrestricted_q']<=1+1.e-10,'projected quality')
    stats.update(phase_restored=1,site_values=data['site_values'],thresholds=data['threshold_values'],
                 swept_limit=data['sweep_limits'],sample_products=data['sample_products'])


def record(t,goal,base,stage,grades,stats,scores,fit_fees):
    x,y=t['x'],t['y']
    a.check(a.sha([x,y])==t['sha']==base['sha']==stage['sha']==grades['sha'],'source')
    a.check(t['prices']=={str(n):a.fees(n) for n in (16,32)},'charges')
    names={s+suffix for suffix in ('','-cold') for s in ('marginal','projected')}
    a.check(set(stage['arms'])==set(grades['arms'])==names and set(stage['log'])=={'16','32'},'membership')
    truth,sign=a.source(t['g'],t['k'])
    cache={}
    for n,suffix in ((16,''),(32,'-cold')):
        key=str(n)
        log=stage['log'][key]
        parent=base['arms']['phase'+suffix]
        a.check(a.encode(parent['spec'])==parent['raw'].encode() and
                a.sha(parent['raw'].encode())==parent['sha'],'parent')
        a.check(log['phase']==base['log'][key]['phase'] and log['prefix']==base['log'][key]['prefix']
                ==a.sha([x[:n],y[:n]]),'prefix')
        fit=stage['arms']['marginal'+suffix]['fit']
        fit_fees.append(fit)
        z={s:stage['arms'][s+suffix]['spec'] for s in ('marginal','projected')}
        inspect(log,dict(z,phase=parent['spec']),x[:n],y[:n],stats)
        for name,m in z.items():
            tag=name+suffix
            arm=stage['arms'][tag]
            spec=dict(m,blank=False,cut=False) if 'code' in m else m
            graph,fields=r.artifact(spec)
            a.check(all(v==arm[k] for k,v in fields.items() if k!='spec'),'artifact')
            a.check(arm['fit']==fit and arm['cost']==b.total(fit,arm['emission']),'cost')
            ok=u.cost(arm['cost'],5) and u.cost(t['cost'],10)
            stats['eligible']+=ok
            stats['programs']+=1
            h=arm['sha']
            law=(tuple(spec['code'])==w.TARGET.get(truth['kind']) if 'code' in spec
                 else spec['kind']==truth['kind'])
            if h not in cache:
                cache[h]=tuple(r.execute(graph,p) for p in (x,goal['x']))
                for out,p in zip(cache[h],(x,goal['x'])):
                    ref=(r.predict(w.refer(p,m['code']),spec) if 'code' in spec else a.predict(m,p))
                    a.check(np.array_equal(out,ref),'D01')
            train,raw=cache[h]
            a.check(np.array_equal(train[:n]*sign,y[:n]),'fit consistency')
            caps=(16,32) if not suffix else (32,)
            a.check(set(grades['arms'][tag])==set(map(str,caps)),'readouts')
            for cap in caps:
                actual=grades['arms'][tag][str(cap)]
                u.cost(actual['cost'])
                result=d.metric(train[:cap],raw,y[:cap],np.asarray(goal['y']),ok)
                expected=dict(result,cost=actual['cost'],artifact=h,wrong=None,law=law)
                a.check(a.canonical(expected)==a.canonical(actual),'held score')
                stats['grades']+=1
                scores[t['k']][f'{tag}/{cap}'].append(actual['hits'])
    a.check(set(grades['execution'])==set(cache),'execution')
    for cost in grades['execution'].values():
        u.cost(cost)


def review(root,buyer,goals):
    tapes=u.archive(root,'tapes-'+buyer)
    base=u.archive(root,'phase-'+buyer)
    stage=u.archive(root,'project-'+buyer)
    grades=u.archive(root,'grade-project-'+buyer)
    stats=Counter()
    scores=defaultdict(lambda:defaultdict(list))
    fit_fees=[]
    for row in zip(tapes,goals,base,stage,grades,strict=True):
        record(*row,stats,scores,fit_fees)
    return dict(stats=stats,sha=a.sha(stage),grades=a.sha(grades),totals=a.sha(scores),
                nominal_fit_cpu=math.fsum(z['cpu'] for z in fit_fees),
                structural={k:scores[k] for k in ('Lag','Run')})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--buyers',nargs='+',default=u.BUYERS)
    args=p.parse_args()
    goals=u.read_goals(args.root)
    print(a.canonical({name:review(args.root,name,goals) for name in args.buyers}).decode())
