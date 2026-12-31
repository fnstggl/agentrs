"""Independent replays of frozen and cold count-channel deployments."""
from collections import Counter
from pathlib import Path
import sys

if __package__:
    from . import check_tariff as t
else:
    import check_tariff as t

c=t.c
check=c.check
STAGES={'16':('16',16),'frozen':('16',32),'cold':('32',32)}
ARMS=('base','static','single','random','coordinate','joint','protected')


def valid(law,recipe):
    if law in c.LAWS[:2]:
        return recipe==c.BASE
    if law=='Rebind':
        return len(recipe)==10 and sorted(recipe.count(j) for j in range(3))==[3,3,4]
    return law in c.LAWS[3:] and c.legal(recipe)


def tree_work(tape,n,item):
    pre=tape['events'][n]['before'] if n<32 else tape['work']
    v=item['bill']
    for name in ('cartesian','children','impossible','observations','cap','width','score_pruned',
                 'prefix_columns','updates','trimmed','immediate_bank','confirm_bank','complete'):
        check(v[name]==pre[name],'bank replay')
    check(v['observations']==n and v['width']==10 and not v['complete'],'state')
    check(v['completion_draws']==v['proposed']==v['design_predictions']==0 and
          v['draws']==1536 and v['planning_questions']==384 and
          v['total']==384*1536 and 0<=v['hits']<=v['total'],'planning')
    check(v['choices']==v['head_fits']+v['duplicate_choices'] and
          v['selection_predictions']==384*(v['head_fits']+1536) and
          v['mutations'] in range(0,961,60),'work')
    check(1536+5*v['rate_clips']<=v['rate_draws']<=6*1536,'sampling')
    check(len(v['masses'])==4 and min(v['masses'])>=0 and abs(sum(v['masses'])-1)<1e-9,'mass')
    if n<32:
        check(v['masses']==tape['events'][n]['masses'],'prefix masses')
    check(item['models']['tree']['loss'] is None,'loss')


def deploy(tape,outcome,grade,arm,warm,active=True):
    g,k=tape['g'],tape['k']
    x,y=t.evidence(tape)
    spec=c.world(g,k)
    goals=c.goals(g)
    target=[c.clean(spec,w) for w in goals]
    names=ARMS if arm=='search' else (arm,)
    eligible=not t.price(tape['cost'],30)
    if warm:
        eligible &= not t.price(warm,30) and tape['cost']['cpu']+warm['cpu']<=30
    check(set(outcome['caps'])=={'16','32'} and set(grade['caps'])==set(STAGES),'cap coverage')
    t.price(grade['cost'],float('inf'))
    results={}
    sequences={}
    counters=Counter()
    cached={}
    worst=[0.,0.]
    for cap in ('16','32'):
        part=outcome['caps'][cap]
        n=int(cap)
        check(part['sha']==c.sha([x[:n],y[:n]]) and set(part['models'])==set(names),'fit evidence')
        check(part['bill']['compiled']==len(names) and part['bill']['bytes']==sum(
              len(m['raw'].encode()) for m in part['models'].values()),'bytes')
        if arm=='tree' and active:
            tree_work(tape['data'],n,part)
        ok=eligible and not t.price(part['cost'],15)
        for name in names:
            m=part['models'][name]
            law,recipe,raw=m['kind'],m['recipe'],m['raw'].encode()
            check(valid(law,recipe),'prior constraints')
            check(raw==c.vm.build(law,recipe).dump().encode(),'compiled identity')
            if raw not in cached:
                data=c.execute(raw,x+goals)
                check(data==[c.channels(law,recipe,w) for w in x+goals],'D01 execution')
                cached[raw]=data
            data=cached[raw]
            if k=='Rebind' and arm=='tree':
                def bins(rule):
                    return sorted(tuple(i for i,j in enumerate(rule) if j==b) for b in range(3))
                if law not in c.LAWS[:3] or bins(recipe)!=bins(spec['recipe']):
                    counters['rebind_mismatch_'+str(g)+'_'+cap]+=1
            if k in c.LAWS[3:]:
                equal=law==k and sorted(recipe)==sorted(spec['recipe'])
                counters['same_'+name+'_'+cap]+=int(equal)
            for label,(freeze,budget) in STAGES.items():
                if freeze!=cap:
                    continue
                issued=grade['caps'][label]
                check(set(issued)==set(names),'graded arms')
                z=issued[name]
                check(z['raw_sha']==c.sha(raw) and z['eligible'] is ok and
                      z['credit']==(z['hits'] if ok else 0),'eligibility or program')
                if label=='frozen':
                    check(z['raw_sha']==grade['caps']['16'][name]['raw_sha'],'frozen')
                dt=t.score(z,data[:budget]+data[32:],y[:budget],target)
                worst=[max(v,t) for v,t in zip(worst,dt)]
                counters.update(deployments=1,failed=int(not ok),goals=128,refit_rows=budget)
                results.setdefault(name,[]).append(z['credit'])
                sequences.setdefault(name,[]).append(z['absolute'])
    counters.update(graph_loads=len(cached),cost_bytes=sum(len(z) for z in cached))
    return results,sequences,counters,worst


def run(folder,arm,buyer):
    setup=None if buyer not in ('balanced','variance') else t.json.loads((folder/f'{buyer}.json').read_text())['cost']
    stages=[t.archive(folder,key,buyer) for key in ('tapes',arm,'grade-'+arm)]
    times={name:[] for name in ('16','32','grade')}
    counters=Counter()
    scores={k:[] for k in c.LAWS}
    losses={k:[] for k in c.LAWS}
    error=[0.,0.]
    for tape,fit,grade in zip(*stages,strict=True):
        rr,aa,work,worst=deploy(tape,fit,grade,arm,setup,buyer=='active')
        counters.update(work)
        scores[tape['k']].append(rr)
        losses[tape['k']].append(aa)
        error=[max(v,g) for v,g in zip(error,worst)]
        for cap,z in fit['caps'].items():
            times[cap].append(z['cost'])
        times['grade'].append(grade['cost'])
    clocks={k:dict(cpu=round(sum(z['cpu'] for z in values),6),max_cpu=max(z['cpu'] for z in values),
                   peak=max(z['kib'] for z in values)) for k,values in times.items()}
    totals={}
    for k,vector in scores.items():
        totals[k]={}
        for a in vector[0]:
            hits=list(zip(*(row[a] for row in vector)))
            loss=list(zip(*(row[a] for row in losses[k])))
            totals[k][a]=dict(hits=[sum(z) for z in hits],solved=[sum(m>=116 for m in z) for z in hits],
                              absolute=[round(sum(z),8) for z in loss],
                              first=[16 if i>=116 else 32 if j>=116 else 33 for i,j in zip(*hits[:2])],
                              reopen=[16 if i>=116 else 32 if j>=116 else 33 for i,j in zip(*hits[::2])])
    return dict(totals=totals,clocks=clocks,max_difference=error,checks=counters,hits=c.sha(scores),
                absolute=c.sha(losses),sources=[c.sha(z) for z in stages])


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('changeover')
    pairs=sys.argv[2:] or ['tree-active',*['search-'+b for b in t.BUYERS]]
    print(c.canonical({s:run(folder,*s.split('-')) for s in pairs}).decode())
