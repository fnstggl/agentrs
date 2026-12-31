"""Verify each registered program on all paid and four-page histories."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from itinerary.review import read_grades as common_grade
if __package__:
    from . import read_detour as p,read_orders as orders,read_choices
else:
    import read_detour as p,read_orders as orders,read_choices
check=p.check
METHODS={'base':read_choices.BASE,'challenge':('rival','identity')}


def diagnose(spec,t,goal,stats):
    """Counterfactual executions only. Never used to choose a program."""
    if len(spec[1])!=9:
        return
    traces=p.trajectory(spec,goal)
    alter=p.trajectory([1-spec[0],spec[1]],goal)
    other=np.array([p.literal(spec,z,True) for z in goal.tolist()])
    changed=traces[:,-1]!=alter[:,-1]
    carried=traces[:,-1]!=other[:,-1]
    check(not np.any(carried) or spec[0]==1,'irrelevant previous record')
    paid=p.predict(spec,t['x'])
    diff=paid!=p.predict([1-spec[0],spec[1]],t['x'])
    stats.update(cases=1,endpoints=len(goal),diff_gate=int(changed.sum()),
                 diff_gate_perm=int(changed[:128].sum()),leaking_prior=int(carried.sum()),
                 leaking_prior_perm=int(carried[:128].sum()),gate_paid16=int(diff[:16].sum()),
                 gate_paid32=int(diff.sum()),ambiguous16=int(not diff[:16].any()),
                 ambiguous32=int(not diff.any()))


def audited(t,fit,graded,b,stage,cnt,totals,perturb):
    ref,code=orders.audit(t,b)
    check(t['sha']==fit['sha']==graded['sha'],'paid data')
    x=p.goals(t['g'])
    z=(p.trajectory(ref,x)[:,-1]+code)%4
    check(graded['truth']==p.sig(z.astype('u1').tobytes()) and
          graded['pages']==p.sig(x.astype('u1').tobytes()),'goal linkage')
    p.eligible(graded['cost'])
    if stage in METHODS:
        check(set(fit['arms'])=={key+s for key in METHODS[stage] for s in ('','-cold')},
              'methods')
    else:
        check(set(fit['arms']) and set(fit['arms'])==
              {key.removesuffix('-cold')+s for key in fit['arms'] for s in ('','-cold')},
              'paired methods')
    add=graded['extras']
    if stage=='base':
        check(list(add)==['oracle'] and add['oracle']['spec']==ref,'oracle')
        diagnose(ref,t,x,perturb[t['k']])
    else:
        check(not add,'extras')
    options=fit['arms']|add
    check(set(options)==set(graded['arms']),'records')
    blocks=p.trials(t['x']),x
    memo={}
    for name,a in options.items():
        method=name.removesuffix('-cold')
        cold=method!=name
        n=32 if cold else 16
        if method!='oracle':
            check(a['prefix']==p.sig([t['x'][:n],t['y'][:n]]),'selection digest')
        key=a['sha']
        if key not in memo:
            first,last=p.execute(a,blocks,cnt)
            memo[key]=(a,first.reshape(-1,2),last)
        prior,paid,out=memo[key]
        check(all(prior[k]==a[k] for k in p.common.BRIEF),'byte metadata')
        cnt.update(releases=1,fit_cpu=a['cost']['cpu'])
        fields=graded['arms'][name]
        check(set(fields)==({'32'} if cold else {'16','32'}),'deadlines')
        for s,result in fields.items():
            try:
                q=common_grade.tally(t,a,paid,out,z,result,int(s),cnt)
            except Exception as e:
                raise ValueError((name,s)) from e
            if method=='oracle':
                check(q['head']==code and q['strata']==[128,128],'reference')
            if method=='identity':
                original=name.replace('identity','rival')
                if original in options:
                    check(all(a[k]==options[original][k] for k in p.common.BRIEF),'same bytes')
                    twin=graded['arms'][original][s]
                    check(all(twin[k]==q[k] for k in q if k not in ('ok','q')),'integrity')
            scope=t['k'] if t['k'] in ('Stay','Return') else 'direct'
            point='fresh' if cold else ('initial' if s=='16' else 'held')
            stat=totals['/'.join((scope,method,point))]
            stat.update(cases=1,hits=int(q['q']*256),perfect=int(q['q']==1),
                        permuted=q['strata'][0]*int(q['ok']),arbitrary=q['strata'][1]*int(q['ok']),
                        paid_exact=int(max(q['counts'])==int(s)*2),
                        true_program=int(a['spec']==ref and q['head']==code),missed=int(not q['ok']))


def run(root,stage,buyers):
    data={}
    for b in buyers:
        tapes,records,grades=(p.read(root,stem+'-'+b)
                              for stem in ('buy',stage,'grade-'+stage))
        bill=Counter()
        totals=defaultdict(Counter)
        perturb=defaultdict(Counter)
        for t,fit,graded in zip(tapes,records,grades,strict=True):
            try:
                audited(t,fit,graded,b,stage,bill,totals,perturb)
            except Exception as err:
                raise ValueError((stage,b,t['g'],t['k'])) from err
        data[stage+'-'+b]=dict(stats=bill,sums=totals,perturb=perturb)
    return data


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=p.ROOT)
    ap.add_argument('--stage',default='base')
    ap.add_argument('--buyers',nargs='+',default=p.BLIND)
    arg=ap.parse_args()
    print(p.pack(run(arg.root,arg.stage,arg.buyers)).decode())
