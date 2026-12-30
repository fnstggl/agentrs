"""Acquire one ordered paid tape with a deterministic action stream."""
from pathlib import Path
import time,resource
from lab.mixture import Forecast,words
from lab.graph import check
from work.route import canonical,commit_once,digest
from .plant import systems,environment,OPEN

BUYERS=('uniform','variance','integrated','fixed')


def stream(group,mode,submit):
    rows=[]
    log=[]
    if mode=='uniform':
        specified=words(827121+group,30,4)
    elif mode=='fixed':
        from .count_design import design
        specified=design('blind',30)
    else:
        check(mode in ('variance','integrated'))
        pool=words(837121+group,28*128,4)
    for t in range(32):
        pred={}
        if t<2:
            w=OPEN[t]
        elif mode in ('uniform','fixed'):
            w=specified[t-2]
        elif t<4:
            w=(0,0,4095*int(t==3),1365)
        else:
            offset=(t-4)*128
            s=pool[offset:offset+128]
            options=s[:64]+tuple(a[:2]+(4095,a[3]) for a in s[64:])
            j,pred=Forecast(rows).choose(options,mode=='integrated')
            pred.update(order=j,proposals=128)
            w=options[j]
        log.append(dict(pred=pred,pre=digest(canonical([rows,w,pred]))))
        rows.append((w,submit(w)))
    return rows,log


def archive(out,methods,groups,limit=None):
    out.mkdir(parents=True,exist_ok=True)
    n=0
    for mode in methods:
        files=['aggregate/live.py','aggregate/plant.py','lab/mixture.py','lab/indicator.py',
               'aggregate/plan.md','aggregate/screen.md']
        if mode=='fixed':
            files.append('aggregate/count_design.py')
        commit_once(out/(mode+'.key'),canonical({p:digest(Path(p).read_bytes()) for p in files}))
        for group in groups:
            for label,spec in systems(group).items():
                f=out/f'{group}-{label}-{mode}.json'
                if f.exists():
                    continue
                submit,tape=environment(spec)
                w=time.monotonic()
                t=time.process_time()
                rows,events=stream(group,mode,submit)
                check(tape==rows)
                cost=(time.process_time()-t,time.monotonic()-w,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                body=dict(rows=rows,actions=events,observations=len(tape),
                          presses=sum(len(word) for word,_ in tape))
                commit_once(f,canonical([body,cost]))
                n+=1
                if n==limit:
                    return
            print(mode,group,flush=True)


if __name__=='__main__':
    from argparse import ArgumentParser
    p=ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('buyers',nargs='+',choices=BUYERS)
    p.add_argument('--groups',nargs='+',type=int,default=list(range(16)))
    p.add_argument('--limit',type=int)
    v=p.parse_args()
    archive(v.out,v.buyers,v.groups,v.limit)
