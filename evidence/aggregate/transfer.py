"""Measure how practice changes the discrete choices, using frozen public tapes."""
from pathlib import Path
import json,resource,sys,time
import numpy as np
import torch
from lab.credit_map import init,predict
from lab.mixture import Forecast,proxy,moments,normalize,words,round_count
from lab.indicator import assemble,check
from lab.reassign import select
from work.route import canonical,digest,commit_once
from .plant import systems,answers,goals
from .pilot import grade,mark
from .train import key

MODELS={'gaussian':None,'untrained':('live',0),'after100':('live',5),
        'after1000':('live',50),'live':('live',500),
        'shuffled':('shuffled',500),'single':('single',500)}


def model(src,name):
    if MODELS[name] is None:
        return None
    mode,step=MODELS[name]
    net=init(mode)
    net.load_state_dict(torch.load(src/mode/f'{step}.pt',weights_only=True))
    if step:
        logs=json.loads((src/mode/'run.json').read_bytes())
        check(key(net)==logs[step-1]['key'])
    return net.eval()


@torch.no_grad()
def proposal(net,rows,probe):
    if net is None:
        return Forecast(rows).mean(moments(probe))
    hist=[w for w,_ in rows]
    y=normalize(rows)[0]
    return predict(net,hist,y[None,:],probe)[0].double().numpy()


def lock(net,rows):
    q=words(847121,256,8)
    target=proposal(net,rows,q)
    terms,edits=select(rows,target)
    vm=assemble(terms)
    return terms,edits,vm.dump(),digest(target.astype('<f8').tobytes())


def trial(src,net,group,k):
    tape=json.loads((src/'obs'/f'{group}-{k}-integrated.json').read_bytes())[0]['rows']
    rows=tuple((tuple(w),v) for w,v in tape)
    t=time.process_time()
    early=lock(net,rows[:16])
    t1=time.process_time()
    late=lock(net,rows)
    t2=time.process_time()
    # No labels or goals until both graphs have been selected.
    system=systems(group)[k]
    test=goals(group)
    y=np.array([answers(system,w) for w in test])
    check(all(answers(system,w)==v for w,v in rows))
    record=dict(paid=digest(canonical(rows)))
    for cutoff,(terms,edits,raw,target) in [(16,early),(32,late)]:
        data=rows[:cutoff]
        expected=proposal(net,data,test)
        if data[0][1]:
            expected=8-expected
        forecast=dict(mark(y,round_count(expected) if not data[0][1] else 8-round_count(8-expected)),
                      mse=float(np.square(y-expected).mean()))
        values={str(j):grade(terms,raw,rows[:j],test,y) for j in (16,32) if j>=cutoff}
        record[str(cutoff)]=dict(edits=edits,terms=terms,raw=digest(raw.encode()),size=len(raw.encode()),
                                 proxy=target,forecast=forecast,score=values)
    return record,dict(early=t1-t,late=t2-t1,judge=time.process_time()-t2,
                       peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def run(src,names):
    out=src/'transfer'
    out.mkdir(exist_ok=True,parents=True)
    lockfiles=['aggregate/'+n+'.py' for n in ['plant','transfer','pilot','train']]+[
        'lab/'+n+'.py' for n in ['credit_map','reassign','mixture','indicator','integer_batch','graph']]
    for name in names:
        net=model(src,name)
        commit_once(out/(name+'.key'),canonical(dict(net=None if net is None else key(net),
                   files={p:digest(Path(p).read_bytes()) for p in lockfiles})))
        for g in range(16):
            for k in systems(g):
                f=out/f'{g}-{k}-{name}.json'
                if not f.exists():
                    t=time.monotonic()
                    row,cost=trial(src,net,g,k)
                    cost['wall']=time.monotonic()-t
                    commit_once(f,canonical([row,cost]))
            print(name,g,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2:] or MODELS)
