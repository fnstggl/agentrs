"""Inference and ordinary memoization under multiple or final-only requests."""
import base64
from collections import Counter
import json
import lzma
from random import Random
import resource
import sys
from time import process_time,monotonic
import numpy as np
from lab.graph import Program,check
from work.route import canonical,commit_once,digest
from . import buyer,cold,equivalence as eq,host,inverse,local
from .acquire import ROOT,TMP,GROUPS
from .compile import build,encode
from .report import read

METHODS=('bank','erase','tables','memo','functional','cold','start')
TIMES=(8,16,24,32)


def pack(g):
    code=[]
    lag=0
    for stage in g:
        s=0
        for i,j,d in stage:
            s|=j<<(4*i)|(8+i)<<(4*j)
            lag|=d<<i
        code.append(s)
    return [*code,lag]


def extend(arm,retained,norm,work):
    if not retained:
        candidates,stats=inverse.bank(norm)
        check(stats['complete'])
        work.update(dict(inversions=1,completions=stats['completions'],joins=stats['joins'],
                       local_rows=stats['local_rows']))
        mass=stats['weights']
        if arm=='tables':
            keep=[[pack(g),eq.signature(g)[1],m] for g,m in zip(candidates,mass,strict=True)]
            check(all(inverse.decode(z[0])==g for z,g in zip(keep,candidates)))
        elif arm=='bank':
            keep=list(zip(candidates,mass))
        else:
            keep=[]
    else:
        seen,prior=retained
        rows=norm[seen:]
        work['predictions']+=len(rows)*len(prior)
        if arm=='tables':
            keep=[z for z in prior if all(eq.response((0,z[1]),a,b)==y for a,b,y in rows)]
            candidates=[inverse.decode(z[0]) for z in keep]
            mass=[z[2] for z in keep]
        else:
            expected=inverse.predict([g for g,m in prior],[q[:2] for q in rows])
            ok=(expected==[q[2] for q in rows]).all((1,2))
            keep=[z for z,v in zip(prior,ok) if v]
            candidates=[z[0] for z in keep]
            mass=[z[1] for z in keep]
    graph,rank=inverse.choose(candidates,mass)
    check(graph is not None)
    work.update(dict(classes=len(candidates),wave_evaluations=rank['wave_evaluations'],
                  ranking_samples=int(not rank['ranking_exact'])))
    return graph,([len(norm),keep] if keep else [])


def matches(plan,rows):
    if isinstance(plan,dict):
        return all(cold.predict(plan,[a,b])==y for a,b,y in rows)
    return buyer.fits(plan,rows)


def serve(arm,paid,tasks,order):
    tick=process_time()
    start=monotonic()
    prefix=[]
    retained=[]
    plan=None
    raw=None
    missed=False
    work=Counter()
    log={}
    for n in order:
        k=len(prefix)
        prefix.extend(paid[k:n])
        norm,head=buyer.normalize(prefix)
        if arm=='start' or buyer.fits(local.ORIGINAL,norm):
            graph=local.ORIGINAL
        elif arm in ('memo','functional') and plan and matches(plan,norm[k:]):
            graph=plan
            work['hits']+=1
        elif arm in ('functional','cold'):
            graph,status=cold.solve(norm)
            work.update(dict(fits=1,capped=int(status['capped']),empty=int(status['empty']),
                       function_tests=status['function_tests'],join_tests=status['joins']))
        else:
            graph,retained=extend(arm,retained,norm,work)
        if graph!=plan:
            raw=(cold.build(graph) if isinstance(graph,dict) else build(graph)).dump()
            plan=graph
            work['compiles']+=1
        packet=canonical([prefix,retained,plan,raw])
        prefix,retained,plan,raw=json.loads(packet)
        vm=Program.load(raw)
        answers=[]
        for question in tasks[n]:
            v=vm.run(encode(question))[-8:]
            answers.append([7-a for a in v] if head else v)
        key=digest(raw.encode())
        usage=resource.getrusage(0).ru_maxrss
        cumulative=process_time()-tick
        missed|=len(packet)>4<<20 or usage>512*1024 or cumulative>15
        log[str(n)]=dict(cpu=cumulative,peak=usage,bytes=len(packet),miss=missed,hash=key,
                         head=head,answers=answers)
    return dict(cpu=process_time()-tick,wall=monotonic()-start,log=log,work=work)


def unit(r):
    h,k=r['group'],r['kind']
    paid=r['paths']['active']['paid']
    tasks={n:host.stream(h,f'service/{n}',16,4) for n in TIMES}
    order=[(a,w) for a in METHODS for w in ('multi','final')]
    Random(f'routing/service/{h}/{k}').shuffle(order)
    records={}
    for a,w in order:
        records[a+'_'+w]=serve(a,paid,tasks,TIMES if w=='multi' else TIMES[-1:])
    goal={str(n):[host.answer(r['graph'],r['head'],q) for q in tasks[n]] for n in TIMES}
    for m in records.values():
        for n,v in m['log'].items():
            v['hit']=0 if v['miss'] else sum(a==y for a,y in zip(v['answers'],goal[n],strict=True))
    return dict(group=h,kind=k,paid=buyer.sha(paid),questions=buyer.sha(list(tasks.values())),
                target=buyer.sha(goal),order=order,results=records)


def prep():
    tick=process_time()
    inverse.prepare()
    cold._dictionary()
    cold._design()
    inverse.permutations8()
    for g in local.library()[:1680]:
        inverse.wires(pack([g])[0])
    return process_time()-tick


def run(h,save):
    rows=[]
    for r in read(h):
        p=TMP/f'service-{h}-{r["kind"]}.json'
        if not p.exists() and not save:
            commit_once(p,canonical(unit(r)))
        q=json.loads(p.read_bytes())
        check((h,r['kind'],buyer.sha(r['paths']['active']['paid']))==(q['group'],q['kind'],q['paid']))
        rows.append(q)
        print(h,q['kind'],round(sum(z['cpu'] for z in q['results'].values()),2),flush=True)
    if save:
        raw=base64.b64encode(lzma.compress(canonical(rows)))
        commit_once(ROOT/f'service-{h}.xz.b64',raw+b'\n')


if __name__=='__main__':
    archive=sys.argv[1]=='archive'
    if not archive:
        print('preparation',prep(),flush=True)
    for i in GROUPS if archive else map(int,sys.argv[1:]):
        run(i,archive)
