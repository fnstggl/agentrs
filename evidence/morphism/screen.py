"""New conventional envelope on historical fixed-buyer data, no re-training."""
import json
from pathlib import Path
from time import process_time,monotonic
import resource
import sys
import lzma
import base64

from lab.patch_space import candidates,screen,solve,split,contains
from lab.field_panel import KINDS
from lab.graph import check
from lab.fieldgate import world,words,quality,refit,geometry,Meter
from work.route import canonical,digest,commit_once

ROOT=Path(__file__).parent
TMP=ROOT/'.cache'


def fit(g,paid):
    return refit(geometry(dict(graph=g)),paid,Meter())


def rows(r):
    key=r['key']
    base,ask,initial,hidden=world(key,r['kind'])
    experiments=[tuple(e['w']) for e in r['fixed']['events']]+words(key,7,16)
    data=initial+[(w,ask(w)) for w in experiments]
    check(len(data)==32 and sum(len(w) for w,y in data)==200)
    return base,data,hidden


def experiment(r):
    t,w=process_time(),monotonic()
    base,data,target=rows(r)
    bank=candidates(base)
    initial=len(bank)
    stats,gs,caps={},dict(start=base['graph'],historical=r['fixed']['g']),{}
    steps=0
    for n in (16,32):
        tick=process_time()
        s=str(n)
        suffix='' if n==16 else '32'
        bank,cost=screen(base,bank,data[n-16:n])
        steps+=cost
        # Full cold solve on every legal candidate. Check monotonic deletion.
        if n==32:
            cold,full=screen(base,candidates(base),data)
            check(full==steps and (bank==cold).all())
            bank=cold
        graphs,info,matrix=solve(base,data[:n],bank,initial)
        stats[s]=dict(info,filter_steps=steps,cpu=process_time()-tick)
        gs.update({key+suffix:g for key,g in graphs.items()})
        if n==32:
            gs['historical32']=r['fixed']['checks']['revised']['g']
        # Evaluator only. Include the reference and all challenger failures.
        gs['reference']=target['graph']
        stats[s]['covered']=contains(matrix,target['graph'])
        check(stats[s]['covered'])
        result={}
        for name,g in gs.items():
            model=fit(g,data[:n])
            q,exact=quality(model,target)
            trace=split(model,target)
            check((trace is None)==exact)
            result[name]=dict(q=q,exact=exact,shortest=trace,head=model['labels'])
            if trace is not None:
                result[name]['observed_fit']=all(
                    run(model,word)==list(y) for word,y in data[:n])
        old=r['fixed']['start' if n==16 else 'late']
        check([result['historical']['q'],result['historical']['exact']]==old)
        if n==32:
            check([result['historical32']['q'],result['historical32']['exact']]==
                  r['fixed']['checks']['revised']['q'])
        caps[s]=result
    return dict(key=r['key'],kind=r['kind'],source=digest(canonical(r)),
        paid=digest(canonical(data)),stats=stats,graphs=gs,caps=caps,cpu=process_time()-t,
        wall=monotonic()-w,peak=resource.getrusage(0).ru_maxrss)


def run(model,word):
    z=0
    y=[model['labels'][0]]
    for a in word:
        z=model['graph'][z][a]
        y.append(model['labels'][z])
    return y


def group(i):
    check(i in range(8))
    for k in KINDS:
        rows=list(map(json.loads,Path(f'dialogue_{i}_{k}.jsonl').read_bytes().splitlines()))
        check(len(rows)==16)
        for j,r in enumerate(rows):
            check((r['key'],r['kind'])==(862000+100*i+j,k))
            yield r


if __name__=='__main__':
    TMP.mkdir(exist_ok=True)
    save=sys.argv[1]=='archive'
    output=[]
    for i in (range(8) if save else map(int,sys.argv[1:])):
        for r in group(i):
            f=TMP/f"check-{r['key']}-{r['kind']}.json"
            if not f.exists() and not save:
                commit_once(f,canonical(experiment(r)))
            unit=json.loads(f.read_bytes())
            check(unit['source']==digest(canonical(r)))
            output.append(canonical(unit)+b'\n')
        print(i,len(output),flush=True)
    if save:
        commit_once(ROOT/'screen.xz.b64',base64.b64encode(lzma.compress(b''.join(output)))+b'\n')
