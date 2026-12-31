"""Recreate paid decisions, locked deployments and signed forecasts of paired edits."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
import math
import numpy as np
if __package__:
    from . import pair_path_check as p
else:
    import pair_path_check as p

v,pilot,sha,equal,check=p.v,p.pilot,p.sha,p.equal,p.check
ARMS=p.ARMS
PHASES=('pick','replay','grade16','grade32')
FIELDS=('prefixes','eligible','paid','gain_over_single','joint','neither_helps',
        'last','hits','complete','absolute_error','later_last','later_hits','later_complete','later_loss')


def clock(value):
    check(len(value)==2 and all(type(t) in (float,int) and t>=0 and math.isfinite(t)
                                for t in value),'timing pair')


def times(phase,bill,locks):
    expected={'total','peak'}
    check(type(bill['peak']) is int and bill['peak']>0,'memory receipt')
    if 'setup' in bill:
        clock(bill['setup'])
        expected.add('setup')
    clock(bill['total'])
    if phase in ('pick','replay'):
        expected.update(locks)
        for n,q in locks.items():
            local=bill[n]
            names={'prepare'}
            if 'skip' not in q:
                names.update(('single','nominate','assemble'))
                names.update('choose-'+arm for arm in (*p.LIMITED,'full'))
                names.update('freeze-'+arm for arm in ARMS)
                ranking=local['nominate']
                check(set(ranking)=={'effects',*('rank-'+a for a in p.LIMITED)},'scoring charges')
                check(all(0<=t<math.inf for t in ranking.values()),'score CPU')
            check(set(local)==names,'generation charges')
            for key in names-{'nominate'}:clock(local[key])
    else:
        stages=[n for n in locks if int(n)<=int(phase[5:])]
        names={'reference',*(a+'-'+n for a in ARMS for n in stages)}
        expected.update(names)
        for name in names:clock(bill[name])
    check(set(bill)==expected,'phase bill')


def grade(case,locks,n):
    scores={}
    for m,q in locks.items():
        if int(m)>n:continue
        for arm,graph in q['graphs'].items():
            actual,paid,fresh=case.execute(graph['tree'])
            equal(graph,actual,'deployed graph bytes')
            sign,loss=v.orientation(paid[:n],case.y[:n])
            prediction=sign*fresh
            good=prediction==case.truth
            item=dict(sha=actual['sha'],sign=sign,errors=loss,answers=prediction.tolist(),
                      hits=int(good.sum()),last=int(good[:,-1].sum()),complete=int(good.all(1).sum()),
                      loss=int(abs(prediction-case.truth).sum()))
            if int(m)==n:
                equal(min(loss),q['actions'][arm]['paid'],'paid graph price')
            scores[arm+'-'+m]=item
    return dict(scores=scores,truth=sha(case.truth.tolist()),lock=sha(locks))


def summary(q,early,later):
    eligible='skip' not in q
    actions=q['actions']
    incumbent=actions['parent']['paid']
    singles=actions['single']['paid']
    out=[]
    for arm in ARMS:
        action=actions[arm]
        result=early[arm]
        refit=later[arm]
        both=action['kind']=='joint'
        neither=both and min(action['singles'])>=incumbent
        check(result['sha']==refit['sha'],'changed image at refit')
        out.append([1,int(eligible),action['paid'],singles-action['paid'],int(both),int(neither),
                    *[u[k] for u in (result,refit) for k in ('last','hits','complete','loss')]])
    return np.array(out,dtype=np.int64)


def one(root,d,g,k,nets):
    name=f'{g}-{k}.json'
    source=v.read(root/'fit'/d/name)[0]
    files={phase:v.read(root/'paired'/phase/d/name) for phase in PHASES}
    frozen=files['pick'][0]
    equal(sorted(frozen),['16','32'],'prefix keys')
    equal(files['replay'][0],dict(hash=sha(frozen),matched=True),'restart receipt')
    for phase,(_,bill) in files.items():times(phase,bill,frozen)
    stats=Counter(cases=1)
    cache={}
    def graph(t):
        key=sha(t)
        if key not in cache:cache[key]=pilot.image(t)[0]
        return cache[key]
    for m in ('16','32'):
        x,y=(np.array(source['tape'][key][:int(m)]) for key in ('x','y'))
        rec,charges=p.reconstruct(x,y,source['models'][m],nets,graph)
        equal(rec,frozen[m],'decision '+m)
        stats.update(charges)
    case=pilot.Case(g,k,d,source,Counter())
    scores={}
    for n in (16,32):
        expected=grade(case,frozen,n)
        equal(files['grade'+str(n)][0],expected,'grade '+str(n))
        for label,item in expected['scores'].items():
            arm,m=label.split('-')
            scores.setdefault((m,n),{})[arm]=item
            stats.update(grades=1)
    stats.update(distinct_programs=len(case.store),
                 refit_changes=sum(scores['16',16][a]['sign']!=scores['16',32][a]['sign'] for a in ARMS))
    rows={m:summary(q,scores[m,int(m)],scores[m,32]) for m,q in frozen.items()}
    return stats,rows,[sha(source),*(sha(files[stage][0]) for stage in PHASES)]


def run(root,weights):
    nets,ids=p.checkpoints(weights)
    stats=Counter()
    summary=defaultdict(lambda:np.zeros((len(ARMS),len(FIELDS)),dtype=np.int64))
    active=defaultdict(lambda:np.zeros((len(ARMS),len(FIELDS)),dtype=np.int64))
    receipt={}
    for d in pilot.DESIGNS:
        receipt[d]=p.source(root,d,ids)
        for g in range(16):
            for k in v.KINDS:
                key=f'{d}/{g}-{k}'
                try:counts,rows,receipt[key]=one(root,d,g,k,nets)
                except Exception as err:raise ValueError(key) from err
                stats.update(counts)
                for m,r in rows.items():
                    scope='control' if k in v.KINDS[:3] else k
                    summary[f'{d}/{scope}/{m}']+=r
                    if d=='active' and m=='16' and scope!='control':active[g]+=r
    equal([stats['cases'],stats['prefixes'],stats['grades']],[240,480,9360],'coverage')
    full=sum(active.values())
    return dict(totals=stats,checked_sha256=sha(receipt),fields=FIELDS,arms=ARMS,
                scores={k:z.tolist() for k,z in summary.items()},
                primary=dict(zip(ARMS,full.tolist(),strict=True)),
                gain_by_group=[active[g][:,3].tolist() for g in range(16)])


if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else v.ROOT/'intervals/.cache'
    print(v.canonical(run(root,Path(sys.argv[2]) if len(sys.argv)>2 else root)).decode())
