"""Keep all paid prefixes and both ungraded decisions before the first score."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np

from coating import host
from lab import coating as vm
if __package__:
    from . import quotient
else:
    import quotient

CASES=[(key,kind) for key in range(71500,71508) for kind in host.KINDS]


def require(ok):
    if not ok:
        raise ValueError('inconsistent receipt')


def compact(x):
    return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':'))


def digest(x):
    return sha256(compact(x).encode()).hexdigest()


def save(path,record):
    with path.open('x') as f:
        f.write(compact(record)+'\n')


def sources():
    p=Path(quotient.__file__)
    return {t.name:sha256(t.read_bytes()).hexdigest() for t in
            (p,p.with_suffix('.cpp'),Path(vm.__file__),Path(host.__file__))}


def deploy_record(model):
    v=vm.build(*model)
    return dict(nodes=len(v.ops),cells=len(v.initial),tables=sum(
        len(a[1]) for op,*a in v.ops if op=='gather'),program=sha256(v.dump().encode()).hexdigest(),
        program_bytes=len(v.dump()))


def trajectory(port):
    buyer=quotient.Buyer()
    x,y,actions,locks=[],[],[],{}
    profile=dict(acquire=[],solve={})
    while len(x)<32:
        if len(x)<2:
            w=[0]*(len(x)+1)
            info={'phase':'opening'}
        else:
            try:
                w,info=buyer.buy_with_stats(x,y)
                profile['acquire'].append(info.pop('cpu_ns'))
            except ValueError as error:
                w=[0]
                info={'phase':'fallback','failure':str(error)}
                profile['acquire'].append(None)
        actions.append(dict(work=info,commit=digest([x,y,w,info])))
        response=port(w)
        x.append(w)
        y.append(response)
        if len(x) in (16,32):
            name=str(len(x))
            try:
                model,info=quotient.solve_with_stats(x,y)
                profile['solve'][name]=info.pop('cpu_ns')
            except ValueError as error:
                model=['Keep',list(range(17))]
                info={'phase':'fallback','failure':str(error)}
                profile['solve'][name]=None
            choice=dict(prefix=digest([x,y]),charges=host.charges(x),work=info,model=model,
                        deployment=deploy_record(model))
            locks[name]=dict(choice,commit=digest(choice))
    return dict(x=x,y=y,actions=actions,locks=locks),profile


def lock(dest):
    rows=[]
    times=[]
    for key,case in CASES:
        start=time.process_time_ns()
        data,profile=trajectory(host.port(host.source(key,case)))
        rows.append(dict(key=key,case=case,**data))
        times.append(dict(key=key,case=case,total=time.process_time_ns()-start,**profile))
    locks=dict(sources=sources(),rows=rows)
    save(dest/'quotient_locks.json',locks)
    save(dest/'quotient_times.json',dict(locks=digest(locks),unit='process_time_ns',rows=times))


def translated(stamp,shape):
    for r in range(8):
        for c in range(8):
            if {((t//8+r)%8)*8+(t+c)%8 for t in stamp}==set(shape):
                return True
    return False


def all_counts(spec,model,head):
    kind,tile,a,b,s=spec
    if model[0]!=('Keep' if kind=='Flip' else kind):
        return None
    if kind in ('Single','Double') and not translated(tile,model[1]):
        return None
    vals={'Keep':np.arange(8,13)*17,'Flip':np.arange(8,13)*17,
          'Offset':np.arange(1,13)*17,'Single':np.arange(17,65),
          'Double':np.arange(34,129)}[kind]
    actual=s*(b+(a*vals+4)//8)
    err=np.abs(vm.predict(vals,head,s)-actual)
    return dict(counts=len(vals),max_error=int(err.max()),outside=int((err>1).sum()))


def grade_case(row):
    key,case=row['key'],row['case']
    spec=host.source(key,case)
    x,y=row['x'],row['y']
    require(len(x)==len(y)==len(row['actions'])==32 and x[:2]==[[0],[0,0]])
    require(list(map(host.port(spec),x))==y)
    for j,act in enumerate(row['actions']):
        require(act['commit']==digest([x[:j],y[:j],x[j],act['work']]))
    goals=host.goals(key)
    truth=[host.detail(spec,w)[1] for w in goals]
    grades={}
    for n in (16,32):
        choice=row['locks'][str(n)]
        require(digest({k:v for k,v in choice.items() if k!='commit'})==choice['commit'])
        require(digest([x[:n],y[:n]])==choice['prefix'] and host.charges(x[:n])==choice['charges'])
        model=choice['model']
        require(choice['deployment']==deploy_record(model))
        program=vm.build(*model).dump()
        m=vm.counts(program,x+goals)
        require(np.array_equal(m,vm.counts(program,x+goals,True)))
        pred_spec=(*model,16,1,1)
        require(m.tolist()==[host.detail(pred_spec,w)[0] for w in x+goals])
        for budget in ([16,32] if n==16 else [32]):
            role=('fresh'+str(n)) if budget==n else 'frozen32'
            head=vm.fit(m[:budget],y[:budget])
            sign=1 if sum(y[:budget])>=0 else -1
            require(sign==spec[4])
            p=vm.predict(m,head,sign)
            grades[role]=dict(head=head.tolist(),paid=vm.grade(y[:budget],p[:budget]),
                              held=vm.grade(truth,p[32:]),iid=vm.grade(truth[:64],p[32:96]),
                              walk=vm.grade(truth[64:],p[96:]),forecast=digest(p[32:].tolist()),
                              counts=digest(m.tolist()),envelope=all_counts(spec,model,head))
    return dict(key=key,case=case,lines=digest(goals),truth=digest(truth),grades=grades)


def grade(dest):
    data=json.loads((dest/'quotient_locks.json').read_text())
    require(data['sources']==sources() and [(q['key'],q['case']) for q in data['rows']]==CASES)
    rows=[grade_case(row) for row in data['rows']]
    summary={}
    for kind in host.KINDS:
        summary[kind]={}
        for name in ('fresh16','frozen32','fresh32'):
            choices=[r['grades'][name] for r in rows if r['case']==kind]
            envelopes=[q['envelope'] for q in choices if q['envelope']]
            summary[kind][name]=dict(held=np.sum([q['held'] for q in choices],axis=0).tolist(),
                                     matched=len(envelopes),
                                     all_within=sum(t['max_error']<=1 for t in envelopes))
    save(dest/'quotient_grades.json',dict(locks=digest(data),summary=summary,rows=rows))
    print(compact(summary))


if __name__=='__main__':
    cmd,folder=sys.argv[1:]
    dest=Path(folder)
    dest.mkdir(exist_ok=True)
    {'lock':lock,'grade':grade}[cmd](dest)
