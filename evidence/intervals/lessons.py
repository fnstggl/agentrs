"""Measured future utilities of paired edits on short practice programs."""
from pathlib import Path
import resource
import sys
import numpy as np
from lab.paired_edits import SHORT,SITES,signals,seed,options,joint,predicts
from rollup.practice import now,since,finish
from work.route import commit_once,canonical,digest
from .small import investigate,opening


def logs(i):
    dense = np.random.default_rng(14896350+i).integers(-3,4,size=(30,8,6))
    return np.concatenate(([opening(0),opening(1)],dense))


def lesson(i):
    ask = investigate(i)
    x = logs(i)
    lots = x.tolist()
    y = np.array([ask(lot) for lot in lots[:16]])
    values = signals(x[:16],SHORT)
    parent,loss,steps = seed(values,y)
    rng = np.random.default_rng(14996350+i)
    sites = SITES[int(rng.integers(len(SITES)))]
    choices,receipts = zip(*(options(values,y,parent,s,rng) for s in sites))
    rows = joint(parent,sites,choices)
    z,paid = predicts(values,y,rows,signals(x[16:],SHORT))
    row = dict(i=i,x=digest(x.astype('i1').tobytes()),y=y.tolist(),parent=parent.tolist(),
               steps=steps,loss=loss,sites=list(sites),ids=np.array(choices).tolist(),
               singles=receipts,**paid)
    row['before'] = digest(canonical(row))
    future = np.array([ask(lot) for lot in lots[16:]])
    good = z==future
    row.update(future=future.tolist(),hits=good.sum((1,2)).tolist(),last=good[:,:,-1].sum(1).tolist())
    return row


def generate(root,lo,hi):
    root.mkdir(exist_ok=True,parents=True)
    files = ('intervals/joint.md','intervals/small.py','intervals/lessons.py','intervals/host.py',
             'intervals/alternatives.cpp','lab/paired_edits.py','lab/interval_fit.py','lab/intervals.py',
             'lab/capture.py','lab/context_credit.py','lab/rollup.py','capture/host.py','rollup/practice.py')
    commit_once(root/'key',canonical({p:digest(Path(p).read_bytes()) for p in files}))
    for j in range(lo,hi):
        path = root/f'{j}.json'
        if not path.exists():
            t = now()
            data = [lesson(i) for i in range(j*20,(j+1)*20)]
            bill = dict(time=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            commit_once(path,canonical([data,bill]))
        print(j,flush=True)


if __name__=='__main__':
    root = Path(sys.argv[1])
    if len(sys.argv)>2:
        generate(root,*map(int,sys.argv[2:]))
    else:
        finish(root)
