"""Secondary fixed contrast. Does accurate linear calibration help exact counts?"""
import time,resource,sys
from pathlib import Path
from work.route import digest,canonical,commit_once
from .count_design import paired
from .plant import OPEN,environment,systems


def run(dest):
    dest.mkdir(exist_ok=True,parents=True)
    files=('aggregate/plant.py','aggregate/count_design.py','aggregate/paired.py')
    commit_once(dest/'paired.key',canonical({p:digest(Path(p).read_bytes()) for p in files}))
    for g in range(16):
        for label,s in systems(g).items():
            f=dest/f'{g}-{label}-paired.json'
            if f.exists():
                continue
            start=time.process_time()
            wall=time.monotonic()
            ask,rows=environment(s)
            log=[]
            for w in (*OPEN,*paired()):
                log.append(dict(pred={},pre=digest(canonical([rows,w,{}]))))
                ask(w)
            body=dict(rows=rows,actions=log,observations=len(rows),presses=sum(len(w) for w,_ in rows))
            cost=[time.process_time()-start,time.monotonic()-wall,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss]
            commit_once(f,canonical([body,cost]))


if __name__=='__main__':
    run(Path(sys.argv[1]))
