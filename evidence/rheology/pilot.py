"""Pretraining screen on the declared two-pressure-response mechanisms."""
from pathlib import Path
import json
import resource
import subprocess
import sys
from time import process_time,monotonic
import numpy as np
from lab.graph import check
from lab.path_memory import dictionary,design,encode,compile_graph,STATIC
from lab.path_baseline import collect,normalize,fit
from work.route import canonical,commit_once,digest
from .host import menu,reading,system,anchors,goals,KINDS,PILOT

ROOT=Path(__file__).parent
TMP=ROOT/'.cache'
ARMS=('start','library','random','ridge','omp','nnls','separate')
BUYERS=('blind','adaptive','special')


def reference(law):
    parts,_=law
    if not parts:
        return [(STATIC,1.)]
    return [(dictionary().index((c,a,b)),float(w*(1 if c else 24-a))) for c,a,b,w in parts]


def deploy(raw,rows,tests,law):
    data=[[encode(w),v] for w,v in rows]
    queries=list(map(encode,tests))
    p=subprocess.run([sys.executable,'-I','-S','-B',str(ROOT/'child.py')],
            input=canonical([raw,data,queries]),stdout=subprocess.PIPE,check=True)
    outputs=json.loads(p.stdout)
    gold=[reading(law,w) for w in tests]
    def errors(v):
        return np.abs(np.array(gold)-v[3])
    return dict(gold=gold,outputs=outputs,
        score={k:int((errors(v)<=20).sum()) for k,v in outputs.items()},
        mae={k:float(errors(v).mean()) for k,v in outputs.items()})


def acquire(h,k,buyer):
    law=system(h,k)
    initial=[[w,reading(law,w)] for w in anchors()]
    offers=menu(h)
    data,pre,mode=collect(initial,offers,lambda w:reading(law,w),buyer)
    check(len(data)==32 and all(len(w)==6 for w,y in data))
    return data,pre,mode


def experiment(h,k,buyer):
    start,wall,child=process_time(),monotonic(),resource.getrusage(-1).ru_utime
    law=system(h,k)
    tests=goals(h)
    rows,history,mode=acquire(h,k,buyer)
    specs={'reference':reference(law)}
    caps={}
    for n in (16,32):
        subset=rows[:n]
        a,y=design([w for w,v in subset]),normalize(subset)
        suffix='' if n==16 else '32'
        for name in ARMS:
            specs[name+suffix]=fit(a,y,name,mode)
        caps[n]=deploy({name:compile_graph(v) for name,v in specs.items()},subset,tests,law)
        check(caps[n]['score']['reference']==128)
    check(all(v[0]==caps[32]['outputs'][key][0] for key,v in caps[16]['outputs'].items()))
    return dict(group=h,kind=k,policy=buyer,paid=rows,history=history,specs=specs,caps=caps,
                charge=14*len(rows),tested=history[-1]['cost']+STATIC*48+48,
                cpu=process_time()-start,wall=monotonic()-wall,
                child=resource.getrusage(-1).ru_utime-child,peak=resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    TMP.mkdir(exist_ok=True)
    for h in map(int,sys.argv[1:]):
        check(h in PILOT)
        for k in KINDS:
            for b in BUYERS:
                file=TMP/f'screen-{h}-{k}-{b}.json'
                if not file.exists():
                    commit_once(file,canonical(experiment(h,k,b)))
                print(file.read_text(),flush=True)
