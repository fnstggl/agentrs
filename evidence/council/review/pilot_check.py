"""Independent replay of canonical D01 bytes and calibration at both caps."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction
import math
from pathlib import Path

if __package__:
    from . import pilot_source as s,pilot_orders as orders
    from .pilot_vm import prove,vm
else:
    import pilot_source as s,pilot_orders as orders
    from pilot_vm import prove,vm

check = s.check


def compare(record,raw,train,y,z,p,ok):
    check(record['artifact']==s.digest(raw.encode()) and record['ok'] is ok
          and record['train']==s.digest(train) and record['goal']==s.digest(z),'execution locks')
    head = s.calibration(train,y)
    values = s.quality(head,z,p) if ok else dict.fromkeys(('q','full','subset','inverse'),Fraction(0))
    h = max(abs(float(v)-a) for v,a in zip(head,record['head'],strict=True))
    q = max(abs(float(v)-record[k]) for k,v in values.items())
    check(h<1e-12 and q<1e-12,'head or grade')
    check((record['q']>=.97)==(values['q']>=Fraction(97,100)),'target')
    return {k:float(v) for k,v in values.items()},dict(head=h,grade=q)


def application(t, target, model, graded, name):
    raw = model['raw']
    allow,v = model['appeal'],s.ranks(model['ranks'])
    proof = prove(raw,allow,v)
    truth = s.world(t['g'],t['k'])[:2]
    wrong,distinct = s.differences((allow,v),truth)
    clock = allow!=truth[0]
    check(distinct==(bool(wrong) or clock),'structural evidence')
    x,y = t['x'],s.flatten(t['y'])
    train,cost = vm(raw,tuple(map(tuple,x)))
    z,_ = vm(raw,tuple(map(tuple,target['x'])))
    check(train==s.signals(x,allow,v) and z==s.signals(target['x'],allow,v),'D01 response')
    deviations = sum(a!=b for a,b in zip(z,s.signals(target['x'],*truth)))
    valid = orders.eligible(t['cost'],10) and orders.eligible(model['cost'],5)
    caps = ('32',) if name.endswith('-cold') else ('16','32')
    check(set(graded)==set(caps),'caps')
    p = bytes(s.flatten(target['p']))
    scores = {}
    errors = Counter()
    for tag in caps:
        stop = 8*int(tag)
        row,err = compare(graded[tag],raw,train[:stop],y[:stop],z,p,valid)
        errors |= Counter(err)
        scores[tag] = dict(**row,wrong_duels=wrong,mode_mismatch=clock,equivalent=not distinct,
                           wrong_bits=deviations,failed=not valid)
    return scores,errors,cost,proof


def grouped(rows):
    by_case = {}
    for k in s.CASES:
        block = [t for key,t in rows.items() if key[1]==k]
        check(len(block)==8,'unit count')
        methods = {}
        for name,record in block[0].items():
            methods[name] = {}
            for cap in record:
                q = [t[name][cap] for t in block]
                stats = {v:math.fsum(t[v] for t in q)/8 for v in ('q','full','subset','inverse')}
                stats.update({v:sum(t[v] for t in q) for v in
                    ('wrong_duels','mode_mismatch','equivalent','wrong_bits','failed')})
                stats['hits'] = sum(t['q']>=.97 for t in q)
                stats['versus_start_harm'] = sum(t['q']<r['start'][cap]['q']-.02
                                                  for t,r in zip(q,block))
                methods[name][cap] = stats
        by_case[k] = methods
    return by_case


def pooled(models):
    shared,extras = [],[]
    for arms in models.values():
        for suffix in ('','-cold'):
            main = arms['projected'+suffix]
            common = main['shared']
            shared.append(common)
            for label,tag in [('projected','project'),('map','map'),('point','joint_point')]:
                v = arms[label+suffix]
                fee = v['emission']
                extras.append(fee)
                s.same(v['shared'],common,'search charge')
                s.same(v['work'],main['work'],'same search')
                s.same([v['appeal'],v['ranks']],v['work'][tag],'chosen result')
                bill = {k:common[k]+fee[k] for k in ('cpu','wall')}
                bill['kib'] = max(fee['kib'],common['kib'])
                s.same(bill,v['cost'],'fit path charge')
    return dict(unique_search=orders.timing(shared),emission=orders.timing(extras))


def buyer(root,tag,held,stages):
    tapes,history = orders.measurements(root,tag,orders.policy)
    models = {key:{} for key in s.KEYS}
    scored = {key:{} for key in s.KEYS}
    archives = {}
    for a,b in stages:
        fitted,graded = [s.read(root,stage+'-'+tag) for stage in (a,b)]
        archives.update({a:s.digest(list(fitted.values())),b:s.digest(list(graded.values()))})
        for key,t in tapes.items():
            fit,grade = fitted[key],graded[key]
            check(fit['sha']==grade['sha']==t['sha'],'same observations')
            arms = fit['arms']
            check(set(arms)==set(grade['arms']) and not (models[key].keys()&arms.keys()),'distinct arms')
            if a=='base':
                orders.baseline(t,arms)
            if a=='fit':
                check(set(arms)=={name+end for name in ('projected','map','point')
                       for end in ('','-cold')},'fit methods')
            models[key].update(arms)
            scored[key].update(grade['arms'])
    maximum,errors = Counter(),Counter()
    names = set(next(iter(models.values())))
    programs = {}
    costs = []
    counts = Counter()
    results = {}
    prefixes = {}
    for key,t in tapes.items():
        check(set(models[key])==names,'arm coverage')
        results[key] = {}
        for name,m in models[key].items():
            records = scored[key][name]
            q,d,c,p = application(t,held[key],m,records,name)
            if name!='oracle':
                n = 32 if name.endswith('-cold') else 16
                before = (name,s.digest([t['x'][:n],t['y'][:n]]))
                check(prefixes.setdefault(before,m['raw'])==m['raw'],'identity on repeated prefixes')
            raw = m['raw']
            programs[raw] = p
            maximum |= Counter(c)
            errors |= Counter(d)
            results[key][name] = q
            costs.extend(v['cost'] for v in records.values())
            counts['programs'] += 1
            counts['applications'] += len(q)
            counts['held_predictions'] += len(q)*3072
            counts['paid_predictions'] += sum(int(n)*8 for n in q)
    fit = {name:orders.timing(r[name]['cost'] for r in models.values()) for name in names}
    saved = dict(shared=pooled(models)) if 'fit' in archives else {}
    return dict(tapes=history,records=archives,counts=counts,grade_cost=orders.timing(costs),**saved,
                costs=fit,max_error=errors,maximum=maximum,distinct=len(programs),
                transitions=sum(v['transitions'] for v in programs.values()),
                result_sha=s.digest(list(results.values())),results=grouped(results))


def report(root,tags,base):
    held,meta = orders.held(root)
    stages = [('base','checks')]
    if not base:
        stages.append(('fit','grade'))
    return dict(held=meta,buyers={name:buyer(root,name,held,stages) for name in tags})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,default=Path('council'))
    cli.add_argument('--base',action='store_true')
    cli.add_argument('buyers',nargs='*')
    args = cli.parse_args()
    print(s.canonical(report(args.root,args.buyers or orders.BUYERS,args.base)).decode())
