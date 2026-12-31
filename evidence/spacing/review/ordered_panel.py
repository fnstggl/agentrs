"""Reproducible public development screen, separating lock and grade steps."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np

from lab import spacing as vm
from spacing import host
if __package__:
    from . import ordered
else:
    import ordered

CASES=[(key,k) for key in range(61200,61208) for k in host.KINDS]


def raw(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)


def digest(obj):
    return sha256(raw(obj).encode()).hexdigest()


def content(data):
    return sha256(data.encode()).hexdigest()


def write(path,obj):
    with path.open('x') as f:
        f.write(raw(obj)+'\n')


def check(ok):
    if not ok:
        raise ValueError('inconsistent receipt')


def sources():
    root=Path(ordered.__file__)
    return {p.name:sha256(p.read_bytes()).hexdigest() for p in
            (root,root.with_suffix('.cpp'),Path(host.__file__),Path(vm.__file__))}


def lock(port):
    ordered.initial.cache_clear()
    x,y,offers,locks=[],[],[],{}
    timer=dict(buyer=[],fresh={})
    buyer=ordered.Buyer()
    while len(x)<32:
        if len(x)<2:
            action=[len(x)]
            bill={'phase':'opening'}
        else:
            action,bill=buyer.buy_with_stats(x,y)
            timer['buyer'].append(bill.pop('cpu_ns'))
        offers.append(dict(work=bill,commit=digest([x,y,action,bill])))
        reply=port(action)
        x.append(action)
        y.append(reply)
        n=len(x)
        if n in (16,32):
            ordered.initial.cache_clear()
            model,bill=ordered.solve_with_stats(x,y)
            timer['fresh'][str(n)]=bill.pop('cpu_ns')
            program=vm.build(*model)
            body=dict(prefix=digest([x,y]),model=model,work=bill,
                      program=content(program.dump()),nodes=len(program.ops),
                      bytes=len(program.dump()),charges=host.charges(x))
            locks[str(n)]=dict(body,commit=digest(body))
    return dict(x=x,y=y,offers=offers,locks=locks),timer


def acquire(root):
    source=sources()
    rows=[]
    times=[]
    for key,case in CASES:
        start=time.process_time_ns()
        row,timer=lock(host.port(host.font(key,case)))
        timer['total']=time.process_time_ns()-start
        times.append(dict(key=key,case=case,**timer))
        rows.append(dict(key=key,case=case,**row))
    saved=dict(sources=source,rows=rows)
    write(root/'ordered_locks.json',saved)
    write(root/'ordered_times.json',dict(locks=digest(saved),units='process_time_ns',rows=times))


def envelope(spec,model,head):
    kind,edges,(a,b,c),sign=spec
    if model[0]!=('Keep' if kind=='Flip' else kind):
        return None
    if kind in ('Touch','Fuse'):
        estimated=model[1]
        if any((edges[i]%3==edges[j]//3)!=(estimated[i]%3==estimated[j]//3)
               for i in range(18) for j in range(18)):
            return None
    all_counts=np.asarray([[n,t,j] for n in range(24,49) for t in range(n+1)
                           for j in range(1 if kind in ('Keep','Flip') else
                                          n//2+1 if kind=='Fuse' else n)])
    oracle=sign*((all_counts@np.array([a,b,-c])+4)//8)
    pred=vm.predict(all_counts,head,sign)
    err=np.abs(oracle-pred)
    return dict(triples=len(err),over_one=int((err>1).sum()),max_error=int(err.max()))


def assess(row):
    x,y=row['x'],row['y']
    key,case=row['key'],row['case']
    spec=host.font(key,case)
    check(len(x)==len(y)==len(row['offers'])==32 and x[:2]==[[0],[1]])
    check(y==list(map(host.port(spec),x)))
    for i,offer in enumerate(row['offers']):
        check(digest([x[:i],y[:i],x[i],offer['work']])==offer['commit'])
    goals=host.goals(key)
    truth=[host.detail(spec,w)[1] for w in goals]
    grades={}
    for n in (16,32):
        lock=row['locks'][str(n)]
        check(lock['commit']==digest({k:v for k,v in lock.items() if k!='commit'}))
        check(lock['prefix']==digest([x[:n],y[:n]]) and lock['charges']==host.charges(x[:n]))
        model=lock['model']
        check(sorted(model[1])==sorted(ordered.DEFAULT))
        program=vm.build(*model)
        s=program.dump()
        check(lock['program']==content(s) and len(program.ops)==lock['nodes'] and len(s)==lock['bytes'])
        z=vm.features(s,x+goals)
        check(np.array_equal(z,vm.features(s,x+goals,True)))
        check(z.tolist()==[[len(w),sum(t%2 for t in w),ordered.count(*model,w)] for w in x+goals])
        for budget in ([16,32] if n==16 else [32]):
            head=vm.fit(z[:budget],y[:budget])
            sign=1 if sum(y[:budget])>=0 else -1
            check(sign==spec[3])
            pred=vm.predict(z,head,sign)
            name='fresh'+str(n) if n==budget else 'frozen32'
            grades[name]=dict(head=head.tolist(),paid=vm.score(pred[:budget],y[:budget]),
                              held=vm.score(pred[32:],truth),predictions=digest(pred[32:].tolist()),
                              envelope=envelope(spec,model,head))
    return dict(key=key,case=case,goals=digest(goals),truth=digest(truth),grades=grades)


def grade(root):
    data=json.loads((root/'ordered_locks.json').read_text())
    check(data['sources']==sources() and [(d['key'],d['case']) for d in data['rows']]==CASES)
    rows=[assess(row) for row in data['rows']]
    summary={}
    for case in host.KINDS:
        selected=[d for d in rows if d['case']==case]
        summary[case]={}
        for variant in ('fresh16','frozen32','fresh32'):
            results=[row['grades'][variant] for row in selected]
            front=[r['envelope'] for r in results if r['envelope'] is not None]
            summary[case][variant]=dict(held=np.sum([r['held'] for r in results],axis=0).tolist(),
                                        same_join_relation=len(front),
                                        envelope_within_one=sum(e['max_error']<=1 for e in front))
    write(root/'ordered_grades.json',dict(locks=digest(data),rows=rows,summary=summary))
    print(json.dumps(summary,sort_keys=True))


if __name__=='__main__':
    cmd,folder=sys.argv[1:]
    root=Path(folder)
    root.mkdir(exist_ok=True)
    {'lock':acquire,'grade':grade}[cmd](root)
