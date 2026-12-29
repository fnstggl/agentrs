"""One host caller. A decision is serialized and recorded before each reply.
Run from evidence with python -m lab.run. The legacy control uses a supplied reader.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from .schema import View,Decision,Step,load,dump,require
from .cost import Meter,reconcile
from .port import FixturePort,PRESS_READ,SAMPLE,RESET
from .isolate import Pipe


def fit(seed,m):
    # Observe final weights of the unchanged calibration code without feeding
    # any scores back into training. Log all five evaluation calls separately.
    import control_power as model
    orig={k:getattr(model,k) for k in ('test','step','assess','forward')}
    last=[]
    phase='training'
    def assess(h,a,cross=False):
        n=int((a!=6).sum()) if not cross else 0
        m.add(phase,readings=n,fees=n*30,fits=len(a),steps=0 if cross else len(a),
              replays=len(a) if cross else 0)
        return orig['assess'](h,a,cross)
    def forward(*args):
        m.add(phase,calls=1)
        return orig['forward'](*args)
    def step(*args):
        m.add(phase,updates=1)
        return orig['step'](*args)
    def save(w,h):
        nonlocal phase
        m.tick('training')
        phase='verification'
        last[:]=[a.copy() for a in w]
        score=orig['test'](w,h)
        m.tick(phase)
        phase='training'
        return score
    model.test,model.assess,model.forward,model.step=save,assess,forward,step
    try:
        model.train(seed)
    finally:
        for k,v in orig.items():
            setattr(model,k,v)
    m.add('training',stored=sum(a.nbytes for a in last))
    m.tick('training')
    return last


def digest(sequence):
    return hashlib.sha256(json.dumps(sequence,separators=(',',':')).encode()).hexdigest()


def work(m,step):
    op=step.decision.command[0]
    read=int(op in (SAMPLE,PRESS_READ))
    m.add('deployment',steps=1,fees=step.paid,readings=read,resets=int(op==RESET),calls=1)


def evaluate(artifact,cases):
    payload=json.dumps([artifact,cases])+'\n'
    result=subprocess.check_output([sys.executable,'-I','-S','-B',
               str(Path(__file__).with_name('judge.py'))],input=payload,text=True)
    return float(result),len(payload)+len(result)


def episode(port,brain,m=None,emit=None,*,scorer=evaluate):
    m=m or Meter()
    v=port.reset()
    initial=dump(v)
    history=[]
    log=[]
    start=brain.bytes
    if hasattr(brain,"begin"):
        brain.begin(v)
    while v.legal:
        d,p=brain.choose(v)
        d.check(v)
        record=dict(before=digest(history),view=dump(v),prediction=dump(d),prob=p)
        log.append(record)
        if emit is not None:
            emit(json.loads(json.dumps(record)))
        post,paid=port.step(d.command)
        row=Step(v,d,post,paid,not post.legal)
        work(m,row)
        if hasattr(brain,"update"):
            brain.update(row)
        history.append(dump(row))
        v=post
    artifact=brain.export(v)
    port.commit(artifact)
    m.add('deployment',traffic=brain.bytes-start,fits=1,stored=len(bytes(artifact)))
    m.tick('deployment')
    cases=list(port.cases())
    result,traffic=scorer(artifact,cases)
    m.add('judging',traffic=traffic,calls=1)
    m.tick('judging')
    return dict(initial=initial,log=log,steps=history,state=digest(history),table=artifact,
                quality=float(result),cases=len(cases),cost=sum(load(s,Step).paid for s in history),
                grading=cases,counters=account(history,brain.bytes-start,artifact,traffic))


def account(history,transport,artifact,judge_bytes):
    meter=Meter()
    for s in history:
        work(meter,load(s,Step))
    meter.add("deployment",traffic=transport,fits=1,stored=len(bytes(artifact)))
    meter.add("judging",traffic=judge_bytes,calls=1)
    return asdict(meter.bill())


def replay(record,brain):
    start=brain.bytes
    history=record['steps']
    require(len(record['log'])==len(history))
    previous=load(record['initial'],View) if 'initial' in record else load(history[0],Step).pre
    if hasattr(brain,"begin"):
        brain.begin(previous)
    for i,s in enumerate(history):
        row=load(s,Step)
        require(previous==row.pre)
        d,p=brain.choose(row.pre)
        require(d==row.decision)
        require(record['log'][i]==dict(before=digest(history[:i]),view=dump(row.pre),
                                       prediction=dump(d),prob=p))
        if hasattr(brain,"update"):
            brain.update(row)
        previous=row.post
    require(not previous.legal and brain.export(previous)==record['table'])
    q,traffic=evaluate(record['table'],record['grading'])
    require(q==record['quality'] and len(record['grading'])==record['cases'])
    require(digest(history)==record['state'])
    require(account(history,brain.bytes-start,record['table'],traffic)==record['counters'])
    require(record['cost']==record['counters']['fees'])
    return True


def proof():
    import control_rig as rig
    meter=Meter()
    w=fit(10,meter)
    with Pipe(w) as brain:
        meter.add('deployment',traffic=brain.bytes)
        offset=brain.bytes
        r=episode(FixturePort(rig.build(1,9057)),brain,meter)
        brain_bytes=brain.bytes-offset
    import numpy as np
    bundle=json.loads(json.dumps(dict(model=[a.tolist() for a in w],episode=r)))
    with Pipe([np.asarray(a) for a in bundle['model']]) as fresh:
        r['replayed']=replay(bundle['episode'],fresh)
        meter.add('verification',calls=len(r['steps'])+1,replays=len(r['steps']),
                  fits=1,traffic=fresh.bytes+r['counters']['traffic']-brain_bytes)
    meter.tick('verification')
    bill=meter.bill()
    reconcile(meter.rows,bill)
    # Coalesce only the repetitive training events after reconciling every raw row.
    totals=Meter()
    for phase in ('training','verification'):
        partial=Meter()
        partial.rows=[r for r in meter.rows if r[0]==phase]
        totals.add(phase,**asdict(partial.bill()))
    totals.rows.extend(r for r in meter.rows if r[0] not in ('training','verification'))
    reconcile(totals.rows,bill)
    return dict(model=bundle['model'],episode=r,replayed=r['replayed'],events=totals.rows,
                raw_count=len(meter.rows),bill=asdict(bill))


if __name__=='__main__':
    if len(sys.argv)==2:
        import numpy as np
        record=json.loads(Path(sys.argv[1]).read_text())
        with Pipe([np.asarray(a) for a in record["model"]]) as brain:
            replay(record["episode"],brain)
        print("Exact decision, export, grade and event bill reproduced")
    else:
        print(json.dumps(proof(),indent=2))
