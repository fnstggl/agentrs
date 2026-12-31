"""Independent application reader. Fit and grade archive stems are parameters."""
from collections import Counter
from fractions import Fraction
from math import fsum
from pathlib import Path
import argparse
if __package__:
    from . import telemetry_vm as vm,telemetry_rank as rank,telemetry_orders as orders
else:
    import telemetry_vm as vm,telemetry_rank as rank,telemetry_orders as orders
s,require=vm.s,vm.s.require


def check_score(actual,artifact,z,labels,signals,truth,valid):
    require(actual['artifact']==artifact and actual['ok'] is valid
            and actual['train']==s.sha(bytes(z)) and actual['goal']==s.sha(bytes(signals)),'execution')
    coeff=s.head(z,labels)
    measures=s.losses(coeff,signals,truth)
    if not valid:
        measures=dict.fromkeys(measures,Fraction(0))
    price=max(abs(float(t)-u) for t,u in zip(coeff,actual['head'],strict=True))
    quality=max(abs(float(t)-actual[k]) for k,t in measures.items())
    require(max(price,quality)<1e-12,'head or quality')
    require((actual['q']>=.97)==(measures['q']>=Fraction(97,100)),'threshold')
    return {key:float(v) for key,v in measures.items()},dict(head=price,quality=quality)


def application(model,graded,tape,goal,name,edit='intact',caps=None):
    posted,edges=model['posted'],model['edges']
    raw=model['raw']
    effective,masks=vm.verify_program(raw,posted,edges,edit)
    digest=s.sha(raw.encode())
    if caps is None:
        caps=('32',) if name.endswith('-cold') else ('16','32')
    require(set(graded)==set(caps),'application deadlines')
    x,y=tape['x'],tape['y']
    held=goal['x']
    train,cost=vm.application(raw,x)
    out,_=vm.application(raw,held)
    require(train==s.clean(x,masks,effective) and out==s.clean(held,masks,effective),'mechanism')
    site=s.instance(tape['g'],tape['k'])
    actual=site.clean(held)
    diffs=sum(i!=j for a,b in zip(actual,out) for i,j in zip(a,b))
    valid=s.eligible(tape['cost'],10) and s.eligible(model['cost'],5)
    errors=Counter()
    stats={}
    for tag in caps:
        n=int(tag)
        measures,delta=check_score(graded[tag],digest,s.flatten(train[:n]),s.flatten(y[:n]),
                s.flatten(out),s.flatten(goal['p']),valid)
        stats[tag]=dict(**measures,ok=valid,structural=(effective==site.posted and
               tuple(masks)==site.edges),errors=diffs)
        errors|=Counter(delta)
    if len(caps)>1:
        require(len({v['artifact'] for v in graded.values()})==1 and
                len({v['goal'] for v in graded.values()})==1,'frozen output')
    return stats,errors,cost


def by_case(groups):
    result={}
    for law,rows in groups.items():
        require(len(rows)==8,'group count')
        q={}
        for arm,stages in rows[0].items():
            q[arm]={}
            for tag in stages:
                trials=[r[arm][tag] for r in rows]
                means={k:fsum(t[k] for t in trials)/len(trials) for k in ('q','walk','sparse','inverse')}
                q[arm][tag]=dict(**means,hit=sum(t['q']>=.97 for t in trials),
                    correct=sum(t['structural'] for t in trials),invalid=sum(not t['ok'] for t in trials),
                    errors=sum(t['errors'] for t in trials))
        result[law]=q
    return result


def audit(folder,buyer,stage,out,edits=None):
    tapes=s.read(folder,'tapes-'+buyer)
    fitted=s.read(folder,stage+'-'+buyer)
    judged=s.read(folder,out+'-'+buyer)
    goals=s.read(folder,'goals')
    peak=Counter()
    errors={'head':0.,'quality':0.}
    extra=Counter()
    samples={k:[] for k in s.CASES}
    names=set(next(iter(fitted.values()))['arms'])
    count=0
    for key in s.KEYS:
        fit,grade,tape=fitted[key],judged[key],tapes[key]
        require(tape['sha']==grade['sha']==fit['sha']==s.sha([tape['x'],tape['y']]),'provenance')
        models,records=fit['arms'],grade['arms']
        require(set(models)==set(records)==names,'method set')
        if stage=='base':
            extra.update(rank.base(tape,models))
        if stage=='fit':
            for suffix in ('','-cold'):
                proj=models['projected'+suffix]
                best=models['map'+suffix]
                require(proj['work']['map']==[best['posted'],best['edges']],'external MAP linkage')
        results={}
        for mode,choice in models.items():
            edit=(edits or {}).get(mode,'intact')
            values,d,c=application(choice,records[mode],tape,goals[key],mode,edit)
            results[mode]=values
            peak|=Counter(c)
            count+=len(values)
            for q,v in d.items():
                errors[q]=max(errors[q],v)
        samples[key[1]].append(results)
    costs={k:s.timing(obj['arms'][k]['cost'] for obj in fitted.values()) for k in names}
    judge=s.timing(t['cost'] for r in judged.values() for scores in r['arms'].values() for t in scores.values())
    return dict(orders=orders.audit(folder,buyer),archives={stage:s.sha(list(fitted.values())),
                out:s.sha(list(judged.values()))},fits=len(fitted)*len(names),applications=count,
                graded_bits=3072*count,extra=extra,max_error=errors,peak=peak,
                table=by_case(samples),groups=s.sha(samples),fit_cost=costs,grade_cost=judge)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('telemetry'))
    parser.add_argument('--fit',default='base')
    parser.add_argument('--grade',default='checks')
    parser.add_argument('buyers',nargs='*')
    opt=parser.parse_args()
    report={b:audit(opt.root,b,opt.fit,opt.grade) for b in opt.buyers or s.BUYERS}
    print(s.canonical(dict(held=orders.goals(opt.root),buyers=report)).decode())
