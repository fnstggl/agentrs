"""Audit fresh and frozen decisions, threshold hits and censoring on two gauge tapes."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import math
import numpy as np
import torch
from gauge.review import gauge_source as s, gauge_vm as vm, monitor_math as a
from gauge.review import induct_read as reader,induct_state as state

METHODS=tuple(state.SNAP)
BUDGETS=(0,1,2,4,8,16,32)
TICKS=(0,1,2,4,8,16)
check=s.check


def practice():
    costs={k:100*v for k,v in s.bill(32).items()}
    summary={}
    for g in range(8):
        known={}
        for m,(history,count) in state.SNAP.items():
            past=state.records(history)[g]
            check(len(past['records'])==100 and past['group']==g and past['arm']==history,'practice')
            seen=set()
            for j,z in enumerate(past['records'][:count//100]):
                u=z['exposure']
                pos=0 if history=='repeat' else j
                check(z['step']==j and u['index']==pos and u['cases']==100 and u['charge']==costs,
                      'exposure')
                seal=(u['orders'],u['replies'])
                check(known.setdefault(pos,seal)==seal,'common exposures')
                seen.add(seal)
            unique=100 if m=='repeat' else count
            check(len(seen)*100==unique,'practice reuse')
            summary[m]=dict(unique=unique,uses=count,actions=unique*320)
    return summary


def line(values,refit):
    # Prices and statuses are kept separate even when the ceiling is attained
    # at the last possible sample.
    hit=next((10*n for n,q in zip(BUDGETS,values,strict=True) if q>=.95),None)
    points=dict(zip(BUDGETS,values,strict=True))
    fallback=[points[max(n for n in points if 10*n<=m)] for m in TICKS]
    return dict(q=values,refit32=refit,capped=320 if hit is None else hit,censored=hit is None,
                improvement=[q-values[0] for q in values],primitive=fallback)


def bill(v,tracker,key):
    total=v['cost']
    work=v['work']
    s.cost(work)
    ok=s.cost(total,5)
    if key is None:
        check(total==work,'initial bill')
    else:
        diff=np.asarray([total[q]-work[q] for q in ('cpu','wall')])
        check(np.min(diff)>0 and total['kib']>=work['kib'],'load amount')
        value=tracker.setdefault(key,diff)
        check(max(abs(diff-value))<1e-11,'inconsistent load within same history')
    return ok


def display(entry,row):
    artifact=entry['artifact']
    _,_,product,curve=reader.functions()
    expanded=artifact['raw'].replace('@product@',product).replace('@curve@',curve)
    check(artifact['sha']==s.sha(expanded.encode()) and row['head']==entry['head'],'wire contents')
    wire=s.canonical([expanded,row['head']])
    check(entry['wire']==len(wire) and entry['delivery']==s.sha(wire),'delivered bytes')


def neural(g,m,x,y,params,entry,notes):
    features,_,_=state.features(x,y)
    log,weights,_=state.infer(params[g,m],features,x)
    check(s.canonical(log)==s.canonical(notes),'snapshot or output')
    lookup=reader.transition(weights,1,entry)
    check(vm.digest(vm.execute(lookup,x))==notes['forecast'],'neural versus VM')
    return lookup


def protocol(t,goal):
    x,y=t['x'],t['y']
    check(len(x)==len(y)==32 and x[:2]==s.OPEN and t['sha']==s.sha([x,y]),'tape')
    check(t['prices']=={str(n):s.bill(n) for n in (16,32)},'price')
    env=s.hidden(t['g'],t['k'])
    rng=s.stream(t['g']+100000)
    for w,bits in zip(x,y,strict=True):
        check(s.reply(env,w,rng.random(8))==bits,'reply')
    return s.cost(t['cost'],10)


def early_check(t,goal,f,c,params,loads,stats,usage):
    g=t['g']-478100
    caps={'1','2','4','8'}
    check(set(f['rows'])==set(c['early'])==caps,'early grid')
    valid=protocol(t,goal)
    usage['buy'].append(t['cost'])
    z=np.array(goal['z'])
    for n in (1,2,4,8):
        x,y=t['x'][:n],t['y'][:n]
        u=f['rows'][str(n)]
        check(u['prefix']==s.sha([x,y]) and u['bill']==s.bill(n),'context')
        records=c['early'][str(n)]
        names={'start'} if n==1 else set(METHODS)
        check(set(records)==set(u['decisions'])==names,'early coverage')
        for m,d in u['decisions'].items():
            r=records[m]
            v=d['artifact']
            if n==1:
                check(v['spec']==a.design(0,[4]*8),'one-order starting map')
                lookup=a.vm(v)
            else:
                log=dict(v['log'],parameters=v['model'])
                lookup=neural(g,m,x,y,params,v,log)
            ok=bill(d,loads,None if n==1 else (g,m)) and valid
            using=vm.execute(lookup,x)
            held=vm.execute(lookup,goal['x'])
            exact=a.score(using,held,y,z,goal['a'],goal['b'],
                          dict(r,artifact=v['sha'],cost=d['work']),ok)
            display(d,r)
            if exact or r['probability_matches']:
                _,_,_,rational=vm.head(using,np.asarray(y))
                check(exact==vm.exact_count(rational,held,z,goal['a'],goal['b']),'independent equality')
                stats[f"hits_{t['g']}_{t['k']}_{n}_{m}_rational_float_{exact}"]+=r['probability_matches']
            stats.update(early=1,early_valid=int(ok),early_neural=int(n>1),
                         exact_prob=exact,logged_matches=r['probability_matches'],wire_bytes=d['wire'])
            usage['early'].append(d['cost'])
    s.cost(c['cost'])


def late_check(t,goal,fit,grade,params,stats,usage):
    g=t['g']-478100
    for n,suffix,stops in ((16,'',(16,32)),(32,'-cold',(32,))):
        x,y=t['x'][:n],t['y'][:n]
        log=fit['logs'][str(n)]
        check(log['prefix']==s.sha([x,y]),'later prefix')
        for m in METHODS:
            v=fit['arms'][m+suffix]
            lookup=neural(g,m,x,y,params,v,log['log'][m])
            train=vm.execute(lookup,t['x'])
            test=vm.execute(lookup,goal['x'])
            check(reader.charges(v,v,False)==s.cost(v['cost'],5),'later construction')
            ok=s.cost(v['cost'],5) and s.cost(t['cost'],10)
            usage['later'].append(v['cost'])
            stats['later_builds']+=1
            for end in stops:
                row=grade['arms'][m+suffix][str(end)]
                check(v['sha']==row['artifact'],'later lock')
                vm.grade(row,train[:end],test,np.asarray(t['y'][:end]),goal,ok,stats)
                usage['grade'].append(row['cost'])
                stats['with_score_over']+=int(v['cost']['cpu']+row['cost']['cpu']>5
                                          or max(v['cost']['kib'],row['cost']['kib'])>524288)


def summarize(data):
    a1=np.array([row['q'] for row in data])
    k=np.array([row['capped'] for row in data])
    censored=np.array([row['censored'] for row in data])
    met=a1>=.95
    sustained=np.logical_and.accumulate(met[:,::-1],axis=1)[:,::-1]
    refit=np.array([row['refit32'] for row in data])
    return dict(mean=np.round(a1.mean(0),8).tolist(),refit32=round(float(refit.mean()),8),
                met=met.sum(0).tolist(),met_refit=int((refit>=.95).sum()),
                restricted_mean=float(k.mean()),censored=int(censored.sum()),
                first_at_320=int(((k==320)&(~censored)).sum()),
                reversal=int((met&(~sustained)).any(1).sum()),
                below_at_cold_after_hit=int(((~censored)&(~met[:,-1])).sum()))


def audit(buyer,goals,params):
    stages=('tapes','early','curve','learn','grade-learn')
    archives=[s.read(k+'-'+buyer) for k in stages]
    usage=defaultdict(list)
    counts=Counter()
    lines=defaultdict(list)
    loads={}
    for t,f,c,fit,gr,goal in zip(*archives,goals,strict=True):
        check(t['sha']==f['sha']==c['sha']==fit['sha']==gr['sha'],'identity')
        early_check(t,goal,f,c,params,loads,counts,usage)
        late_check(t,goal,fit,gr,params,counts,usage)
        check(set(c['lines'])==set(METHODS),'methods')
        target=(32*goal['a']+goal['b']*np.asarray(goal['z']))/3200
        zero=1.-float(np.mean(np.abs(target-.5)))
        for m in METHODS:
            pts=[zero,c['early']['1']['start']['q']]
            pts.extend(c['early'][str(n)][m]['q'] for n in (2,4,8))
            pts.extend([gr['arms'][m]['16']['q'],gr['arms'][m+'-cold']['32']['q']])
            row=line(pts,gr['arms'][m]['32']['q'])
            check(s.canonical(row)==s.canonical(c['lines'][m]),'line')
            if not row['censored'] and row['capped']==320:
                counts[f"first_at_320_{t['g']}_{t['k']}_{m}"]+=1
            counts['curves']+=1
            lines[m,t['k']].append(row)
    check(len(loads)==48 and all(len(v)==8 for v in lines.values()),'counts')
    costs={k:dict(n=len(v),cpu=math.fsum(d['cpu'] for d in v),maximum=max(d['cpu'] for d in v),
                  peak=max(d['kib'] for d in v)) for k,v in usage.items()}
    summary={m:summarize([d for k in s.LAWS for d in lines[m,k]]) for m in METHODS}
    detail={k:summarize(lines['live',k]) for k in s.LAWS}
    gaps={}
    for k in ('Filter','Flux'):
        diff={}
        for m in ('shift','repeat'):
            z=np.asarray([a['improvement'] for a in lines['live',k]])
            w=np.asarray([a['improvement'] for a in lines[m,k]])
            diff[m]=np.round(100*(z-w).mean(0),7).tolist()
        gaps[k]=diff
    return dict(counts=counts,costs=costs,methods=summary,live=detail,live_minus=gaps,
                early=s.sha(archives[1]),curves=s.sha(archives[2]))


def run(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models={(g,m):state.load(root,g,m) for g in range(8) for m in METHODS}
    seal=s.goals()
    goals=s.read('goals')
    return dict(orders=BUDGETS,primitive=TICKS,practice=practice(),goals=seal['seal'],
                reports={q:audit(q,goals,models) for q in ('info','horizon')})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prior',type=Path,default=state.ROOT)
    args=parser.parse_args()
    print(s.canonical(run(args.prior)).decode())
