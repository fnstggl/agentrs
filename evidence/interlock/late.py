"""Delayed-information and true-fragment binding diagnostics on exposed cases."""
import json
from itertools import permutations
from random import Random
import resource
import sys
import time

import numpy as np
from lab.interlock import all_programs, compile_vm, simulate, check
from lab.induce_register import fresh,sha
from work.route import canonical, commit_once
from .study import ROOT, TMP, GROUPS, PRIOR, ordered, score, stage, rebind
from .host import Device, offers


def binding(h,k,b,tape):
    d=Device(h,k,b,True)
    f=list(d.reference()[4:])
    data=[(x,d.answer(x)) for x in offers(tape,50)[::4]]
    bound,work=rebind(f,data)
    truth=list(map(d.answer,d.test()))
    ref=list(d.reference())
    trees={'fragment':bound,'full':ref}
    out=stage({n:compile_vm(t) for n,t in trees.items()},data,d.test())
    # Enumerate only actual host-possible alternatives, keeping the coding fixed.
    possible=sorted({(*sorted([gate-1,v-1]),u-1,5,*f)
                  for u,v,gate in permutations(range(1,6),3) if u<v})
    choices=np.array(possible,dtype=np.int16)
    candidates=choices[((1-simulate(choices,[x for x,_ in data]))==[y for _,y in data]).all(1)]
    check(len(candidates)>0)
    mismatch=(1-simulate(candidates,d.test()))!=truth
    ix=np.argwhere(mismatch)
    witness=None
    if len(ix):
        j,i=map(int,ix[0])
        witness=[candidates[j].tolist(),i]
    # Full structure doesn't guarantee both outputs are represented in the paid sample.
    return dict(work=work,trees=trees,outputs=out,score=score(out,truth),compatible=len(candidates),
                distinct=len(np.unique(mismatch,axis=0)),witness=witness)


def delayed(r):
    h,k,b,tape=(r[n] for n in ('group','kind','side','tape'))
    d=Device(h,k,b)
    rank=np.array(PRIOR[h]['rank'])
    # Charge each diagnostic branch separately. First 24 are unique synchronized
    # inputs. Last eight use one legal offer at each step, blinded to the wiring.
    rng=Random(tape+39104)
    startup=rng.sample(range(128),24)
    words=[[63*((i>>s)&1) for s in range(7)]+[63*(j%2)] for j,i in enumerate(startup)]
    initial=[(x,d.answer(x)) for x in words]
    check(all((x[-1]&1)==a for x,a in initial))
    def tail(i):
        xs=[offers(tape,j)[i] for j in range(16,24)]
        return [(x,d.answer(x)) for x in xs]
    observed=initial+tail(0)
    changed=initial+tail(1)
    checkpoint=ordered(initial[:16],rank)[16]
    extra=rng.sample(sorted(set(range(128))-set(startup)),8)
    neutral=[[63*((i>>s)&1) for s in range(7)]+[63*(j%2)] for j,i in enumerate(extra)]
    paths=dict(late=observed,mutation=changed,old=initial[:16]*2,
               suppress=observed[:24],neutral=initial+[(x,d.answer(x)) for x in neutral],withheld=initial[:16])
    results={}
    for name,data in paths.items():
        snapshots=ordered(data,rank)
        check(snapshots[16]==checkpoint)
        results[name]=snapshots[len(data)]
    # Synchronized words cannot split the registered twins, but can
    # still eliminate other nuisance programs in the full grammar.
    check(all(d.answer(x)==(x[-1]&1) for x in neutral))
    check(results['suppress']['remaining']>=results['neutral']['remaining'])
    g=all_programs()
    trees={'frozen':checkpoint['program'],**{name:v['program'] for name,v in results.items()}}
    work={'frozen':checkpoint['work'],**{name:v['work'] for name,v in results.items()}}
    for mode in ('pooled','best','conventional','enumerate'):
        j,c,_=fresh(observed,rank,mode)
        trees[mode]=g[j].tolist()
        work[mode]=c
    check(max(work.values())<=10_000_000)
    out=stage({key:compile_vm(tree) for key,tree in trees.items()},observed,d.test())
    truth=list(map(d.answer,d.test()))
    first=next((j+1 for j,(x,y) in enumerate(observed) if y!=(x[-1]&1)),None)
    return dict(group=h,kind=k,side=b,tape=tape,checkpoint=sha(checkpoint),
                original=observed,mutation=changed[24:],first=first,paid_per_path=320,
                support={key:v['remaining'] for key,v in results.items()},
                work=work,trees=trees,outputs=out,score=score(out,truth),
                recipient=binding(h,k,b,tape))


if __name__=='__main__':
    TMP.mkdir(exist_ok=True)
    for h in map(int,sys.argv[1:]):
        check(h in GROUPS)
        p=TMP/f'late{h}.jsonl'
        if not p.exists():
            rows=[]
            for r in map(json.loads,(ROOT/'rows.jsonl').read_text().splitlines()):
                if r['group']!=h or r['kind'] not in ('latch','reset'):
                    continue
                start,clock,child=time.process_time(),time.monotonic(),resource.getrusage(-1).ru_utime
                a=delayed(r)
                a.update(cpu=time.process_time()-start,wall=time.monotonic()-clock,
                         child=resource.getrusage(-1).ru_utime-child)
                rows.append(a)
            check(len(rows)==4)
            commit_once(p,b''.join(canonical(a)+b'\n' for a in rows))
        print(h,flush=True)
