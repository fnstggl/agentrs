"""Readback of decisions at 24 and 32. All interventions branch from the original 16."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.linalg import cho_factor,cho_solve

from survey.review import survey_math as sensor, read_survey as u, read_deploy as grades
from survey.review import waypoint_math as w, waypoint_forward as nets, read_waypoint as base

check = sensor.check
ARMS = ('frozen','revised','fresh')
MOVES = sensor.canonical(sensor.STEPS).decode()
DIVERT = [0,2,0,1,1,2,3,0,3,2,2,1]


def fork(raw,name):
    first = raw[:16]
    repeat = first[2:10]
    suffixes = dict(actual=raw[16:32],repeated=first[2:]+first[2:4],neutral=first[2:3]*16,
                    late=repeat+raw[16:24],cross=repeat+[[p[0]]+DIVERT for p in repeat])
    return first+suffixes[name]


def trace(t,branch,z):
    u.cost(z['construction'])
    x = fork(t['x'],branch)
    for i,word in enumerate(x):
        sensor.word(word,12,i)
    law,sign = sensor.source(t['g'],t['k'])
    y = (sensor.predict(law,x)*sign).tolist()
    if branch!='cross':
        check(fork(t['y'],branch)==y,'reused readings')
    expected = dict(x=x,y=y,sha=sensor.sha([x,y]),prices=sensor.fees(32),
                    new_actions=480*int(branch=='cross'))
    check(sensor.canonical(z['tape'])==sensor.canonical(expected),'branch data or action count')
    return x,y


def orient(ids,relative,factor,seen,n):
    # Anchor the first parity component positive and select a low-energy assignment.
    design = relative[seen,None]*np.eye(ids.max()+1)[ids[seen]]
    energy = design.T@cho_solve(factor,design)
    random = np.random.Generator(np.random.PCG64(46500+3*n))
    dimension = len(energy)
    signs = random.choice([-1.,1.],(32,dimension))
    signs[0] = 1.
    signs[1] = 1-2*(np.linalg.eigh(energy)[1][:,0]<0)
    for _ in range(24):
        cost = 0
        for j in random.permutation(dimension):
            gap = signs[:,j]*(signs@energy[:,j])-energy[j,j]
            switch = gap>1.e-10
            cost += switch.sum()
            signs[switch,j] = -signs[switch,j]
        if cost==0:
            break
    signs *= signs[:,0,None]
    quality = (signs*(signs@energy)).sum(1)
    return (relative*signs[quality.argmin(),ids]).astype(np.int8)


def options(x,y,group,seal,root):
    simple = u.compact(x,np.abs(y))
    if simple:
        return simple[0],None
    feasible = w.feasible(x,y)
    check(bool(feasible),'support')
    seen = np.flatnonzero(feasible[0][2])
    f = cho_factor(nets.literal_covariance()[np.ix_(seen,seen)])
    fields = []
    codes = []
    for code,ids,relative in feasible:
        check(np.array_equal(np.flatnonzero(relative),seen),'site consistency')
        labels = orient(ids,relative,f,seen,len(x))
        codes.append(list(code))
        fields.append(labels)
    unique,inv = np.unique(fields,axis=0,return_inverse=True)
    inv = inv.reshape(-1)
    views = nets.frames(unique,len(x))
    weights = nets.weights(root,group,'live',seal)
    z = nets.forward(weights,views)
    present = views[:,0]!=0
    test = (views[:,1:]==0)&present[:,None]
    check(np.array_equal(test.sum(1),present),'fold partition')
    residual = np.logaddexp(0.,-z[:,1:]*views[:,:1])*test
    losses = residual.sum((1,2))/present.sum(1)
    predicted = np.where(present,views[:,0],z[:,0])>0
    return None,(predicted[inv],dict(weights=seal,bank=codes,loss=losses[inv].tolist(),
                                    scores=sensor.sha(z.tobytes())))


def decision(old,record,revised,first,trial):
    # Check what an incumbent can retain, separately from cold choice.
    if revised and first is None:
        spec,meta = old['spec'],dict(choice='unchanged')
    elif trial[0] is not None:
        spec,meta = trial[0],dict(choice='simple')
    else:
        values,info = trial[1]
        keep = old['spec'].get('code') if revised else None
        retain = keep in info['bank']
        i = info['bank'].index(keep) if retain else int(np.argmin(info['loss']))
        meta = dict(info,index=i,choice='retained' if retain else 'ranking')
        spec = dict(kind='program',code=info['bank'][i],field=values[i].astype(int).tolist())
    if revised:
        meta['first'] = first
    check(sensor.canonical(record['log'])==sensor.canonical(meta),'revision or ranking')
    check(spec==record['spec'],'selected record')


def deploy(arm,x,goal,y,old,buyer_ok,sign):
    raw = arm['raw'].replace('@move@',MOVES)
    spec = arm['spec']
    ok = base.check_bytes(dict(arm,raw=raw),spec,arm['fit']) and buyer_ok
    train,trial = (w.execute(spec,raw,t) for t in (x,goal['x']))
    check(np.array_equal(train,w.simulate(spec,x)) and
          np.array_equal(trial,w.simulate(spec,goal['x'])),'D01 semantics')
    row = grades.metric(train,trial,y,np.array(goal['y']),ok)
    check(row['head']==sign,'head')
    code = spec.get('code')
    change = 'none'
    if arm['sha']!=old['sha']:
        if code is None:
            change = 'control'
        elif code==old['spec'].get('code'):
            change = 'field'
        else:
            change = 'reference'
    return dict(row,change=change,artifact=arm['sha'],code=code)


def evidence(x,y,old):
    z = w.execute(old['spec'],old['raw'],x)
    sign,_ = sensor.fit(z,y)
    wrong = np.flatnonzero((z*sign!=y).any(axis=1))
    return int(wrong[0])+1 if len(wrong) else None


def group(t,locked,z,grade,goal,root,seal,names,counts):
    key = t['g']-452400
    old = locked['arms']['live']
    check(old['sha']==z['original'] and locked['sha']==z['sha']==t['sha']==grade['sha']
          ==sensor.sha([t['x'],t['y']]),'initial commitment')
    check(t['prices']=={str(n):sensor.fees(n) for n in (16,32)},'base actions')
    check(set(z['cases'])==set(names)==set(grade['cases']),'interventions')
    _,sign = sensor.source(t['g'],t['k'])
    u.cost(grade['cost'])
    buyer_ok = u.cost(t['cost'],10)
    choices = {}
    memo = {}
    for name in names:
        branch = z['cases'][name]
        x,y = trace(t,name,branch)
        when = evidence(x,y,old)
        check(when is None or (when>16 and (name=='actual' or (name in ('late','cross') and when>24))),
              'first contradiction')
        result = {}
        counts.update(branches=1,new_actions=branch['tape']['new_actions'],nominal_actions=480)
        check(set(branch['calls'])=={'24','32'},'deadline coverage')
        for n in (24,32):
            x0,y0 = x[:n],y[:n]
            prefix = sensor.sha([x0,y0])
            log = branch['calls'][str(n)]
            check(prefix==log['prefix'] and log['prices']==sensor.fees(n),'deadline data')
            if prefix not in memo:
                memo[prefix] = options(x0,y0,key,seal,root)
            first = evidence(x0,y0,old)
            check(first==(when if when is not None and when<=n else None),'future contrast')
            out = {}
            for arm in ARMS:
                rec = old if arm=='frozen' else log[arm]
                if arm!='frozen':
                    decision(old,rec,arm=='revised',first,memo[prefix])
                row = deploy(rec,x0,goal,y0,old,buyer_ok,sign)
                check(arm=='frozen' or row['paid_wrong']==0,'consistent selection')
                out[arm] = row
                counts.update(graded=1,eligible=int(row['ok']))
            counts['same_as_fresh'] += int(out['revised']['artifact']==out['fresh']['artifact'])
            if name=='cross' and n==32 and t['k'] in ('Lag','Run'):
                counts['resolved_cross'] += int(tuple(out['revised']['code'])==w.TARGET[t['k'].lower()])
                counts['single_cross_reference'] += int(len(log['fresh']['log']['bank'])==1)
            result[str(n)] = out
        expected = dict(scores=result,first=when)
        check(sensor.canonical(grade['cases'][name])==sensor.canonical(expected),'grade')
        choices[name] = expected
    for name in ('neutral','repeated','late','cross'):
        if name in choices:
            check(choices[name]['scores']['24']['revised']['artifact']==old['sha'],'24 evidence')
    check(all(v['scores'][n]['frozen']['artifact']==old['sha'] for v in choices.values()
              for n in ('24','32')),'frozen')
    for name in ('late','cross'):
        if name in choices:
            check(choices[name]['scores']['24']==choices['repeated']['scores']['24'],'joint 24')
    return choices


def panel(buyer,goals,seals,root):
    names = ['actual','repeated','neutral','late']+(['cross'] if buyer=='strips' else [])
    tapes,fits,branches,gradeset = [u.archive(Path('survey'),s+'-'+buyer)
                                   for s in ('tapes','learn','late','late-grade')]
    totals = Counter()
    classes = defaultdict(list)
    for tape,locked,z,report,goal in zip(tapes,fits,branches,gradeset,goals,strict=True):
        result = group(tape,locked,z,report,goal,root,seals[tape['g']-452400,'live'],names,totals)
        classes[tape['k']].append(result)
    return dict(counts=totals,grades=sensor.sha(gradeset),cases=aggregate(classes,names))


def aggregate(classes,names):
    out = {}
    for k,cases in classes.items():
        if k in ('Flat','Flip'):
            check(all(v['first'] is None for case in cases for v in case.values()),'control drift')
            continue
        stats = {}
        for b in names:
            first = [c[b]['first'] for c in cases]
            final = [c[b]['scores']['32'] for c in cases]
            hits = {m:[q[m]['hits'] for q in final] for m in ARMS}
            changes = Counter(q['revised']['change'] for q in final)
            delta = [x-y for x,y in zip(hits['revised'],hits['frozen'])]
            strata = [i for i,t in enumerate(first) if t is not None and t>24]
            matched = {}
            for arm,branch in [('frozen',b),('revised','repeated'),('revised','neutral'),('fresh',b)]:
                difference = [hits['revised'][i]-cases[i][branch]['scores']['32'][arm]['hits'] for i in strata]
                matched[arm+'-'+branch] = [sum(difference),sum(v>0 for v in difference),sum(v<0 for v in difference)]
            stats[b] = dict(first=first,hits=[sum(hits[m]) for m in ARMS],changes=changes,
                            gains=delta,cohort=len(strata),cohort_diffs=matched)
        out[k] = stats
    return out


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path(sys.argv[1]) if len(sys.argv)>1 else Path('work/.cache/survey/learn')
    goals = u.read_goals(Path('survey'))
    seals = base.hashes(Path('survey'))
    result = {b:panel(b,goals,seals,root) for b in ('rival','strips')}
    print(sensor.canonical(result).decode())
