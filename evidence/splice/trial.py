"""Timed preflight at the scope of a local synthesis kernel."""
from random import Random
import json
from time import process_time
from pathlib import Path
import resource
import sys
from lab.graph import check,Program
from lab.returns import Exhausted
from work.route import canonical,commit_once,digest
from . import inverse,cold,access

SHAPES=((2,3),(3,3),(3,4),(4,4),(4,6),(5,5))
ROOT=Path(__file__).parent


def sample(s,a):
    rng=Random(491123)
    table=[rng.randrange(s) for _ in range(s*a)]
    def word():
        return [rng.randrange(a) for _ in range(rng.randrange(2,9))]
    def measure(w):
        u=0
        for x in w:
            u=table[u*a+x]
        return u
    rows=[]
    for i in range(32):
        w=word()
        rows.append([w,measure(w)])
    return table,rows,[word() for _ in range(8)],measure


def run(s,a):
    table,rows,queries,measure=sample(s,a)
    t=process_time()
    known,questions=access.reconstruct(s,a,measure)
    rebuilt=Program.load(inverse.build(known,s,a).dump())
    for state,path in access.observed_paths(table,s,a).items():
        for i in range(a):
            check(known[state*a+i]==table[state*a+i])
    check(all(rebuilt.run(w)[-1]==y for w,y in questions+rows))
    control=dict(words=len(questions),events=sum(len(w) for w,y in questions),
                 table=known,rows=questions,cpu=process_time()-t,
                 behavior_mass=access.equivalent_count(known,s,a))
    t=process_time()
    belief=inverse.Belief(s,a)
    try:
        for w,y in rows:
            belief.observe(w,y)
        size=belief.count()
    except Exhausted:
        size=None
    smoke=dict(cpu=process_time()-t,count=size,meter=belief.meter(),trace=belief.log)
    del belief
    runs={}
    for n in [16,32]:
        reference=None
        for method in ('demand','chronological','shortest','event'):
            paid=rows[:n]
            t=process_time()
            if method=='demand':
                r=cold.solve(s,a,paid,queries)
            else:
                ordered=sorted(paid,key=lambda xy:(len(xy[0]),xy)) if method=='shortest' else paid
                order=sorted(range(s*a),key=lambda i:i%a) if method=='event' else None
                r=inverse.solve(s,a,ordered,queries,order=order)
            r['cpu']=process_time()-t
            if r['complete']:
                z=(r['count'],r['forecasts'])
                if reference is not None:
                    check(z==reference)
                reference=z
                check(r['count']>=control['behavior_mass'] and r['witness'] is not None)
                check(all(sum(v)==r['count'] and v[measure(w)]>0 for v,w in zip(r['forecasts'],queries,strict=True)))
            else:
                check(r['count'] is None and r['forecasts'] is None)
            if r['witness'] is not None:
                vm=inverse.build(r['witness'],s,a)
                raw=vm.dump()
                r['hash']=digest(raw.encode())
                vm=Program.load(raw)
                check(all(vm.run(w)[-1]==y for w,y in paid))
                r['hits']=sum(vm.run(w)[-1]==measure(w) for w in queries)
                if r['complete']:
                    r['identified']=access.equivalent_count(r['witness'],s,a)==r['count']
            runs[f'{n}/{method}']=r
    return dict(shape=[s,a],table=table,rows=rows,queries=queries,control=control,
                smoke=smoke,methods=runs,peak=resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    cold.prepare()
    cases=[]
    for s,a in SHAPES:
        p=ROOT/f'.cache/size-{s}-{a}.json'
        if not p.exists():
            commit_once(p,canonical(run(s,a)))
        case=json.loads(p.read_bytes())
        check(case['shape']==[s,a])
        cases.append(case)
        print(s,a,case['control']['words'],[(v['count'],round(v['cpu'],3))
                    for k,v in case['methods'].items() if k.startswith('32/')],flush=True)
    commit_once(ROOT/'trial.json',canonical(cases))
