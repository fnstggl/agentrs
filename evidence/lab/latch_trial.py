"""Host for the D09 hidden-state challenge. One label per entire trace."""
from random import Random
from pathlib import Path
from time import process_time_ns
import json
import sys
import numpy as np
from .worlds.relay import gate
from .latch import (buy,weights,restart,readout,compile_graph,terminal,choose,
                    simple,ALL,GRAPHS,CANON,narrow,orbit)

KINDS=('recurring','unrelated','keep','relabel')


def device(key,i,kind):
    rng=Random(f'controller-generation/{key}/{i}')
    if kind in ('keep','relabel'):
        return lambda w:(w[-1]&1)^int(kind=='relabel')
    source=(f'undocumented-{key}/{i}/False' if kind=='recurring' else
            f'independent-gate/{key}/{i}')
    hidden=gate(Random(source))
    pins=rng.sample(range(4),4)
    root=gate(rng)
    def reply(word):
        memory=0
        for action in word:
            a,b,c,d=[(action>>j)%2 for j in pins]
            value=(hidden>>(a*4+b*2+c))%2
            memory=(root>>(value*4+d*2+memory))%2
        return memory
    return reply


def parts(graphs):
    return sorted({min(orbit(q[0])) for g in graphs if g is not None and type(g)==list
                   for q in g[1:] if type(q)==list})


def history(folder,key):
    rows=list(map(json.loads,(Path(folder)/f'{key}.jsonl').read_text().splitlines()))
    a=[r['graph'] for r in rows if r['kind']=='alien']
    b=[r['handoff']['other_graph'] for r in rows if r['kind']=='transplant']
    assert len(a)==len(b)==3
    return parts(a),parts(b)


def words(r,n,length):
    return [[r.randrange(16) for j in range(length)] for i in range(n)]


def grade(graph,data,questions):
    labels=readout(graph,data)
    return sum(labels[terminal(graph,w)]==answer for w,answer in questions)/len(questions)


def fixed(data,parts,anchor):
    # Restrict the internal component to the bank. Even this frozen comparator
    # is allowed to fit a completely novel outer rule from scratch.
    if simple(data):
        return None,0
    ids=ALL[np.isin(CANON,parts)]
    if not len(ids):
        return None,0
    errors=np.zeros(len(ids),np.int32)
    from .latch import predict
    for w,y in data:
        errors+=predict(ids,w)!=y
    return choose(ids[errors==errors.min()],weights([]),anchor),len(ids)*sum(len(w) for w,y in data)


def case(key,i,kind,own,other):
    seed=f'latch-7701/{key}/{i}'
    host=device(key,i,kind)
    start=process_time_ns()
    def measure(block):
        return [[w,host(w)] for w in block]
    initial=measure(words(Random('start'+seed),8,5))
    passive=words(Random('passive'+seed),8,6)
    late=words(Random('later'+seed),16,7)
    anchor=words(Random('ranking'+seed),128,8)
    def shop(p,blind=False):
        calls=[]
        def ask(w):
            assert len(calls)<8
            y=host(w)
            calls.append([w,y])
            return y
        g,events,work=buy(p,initial,ask,anchor,seed,blind)
        assert [z['word'] for z in events]==[w for w,y in calls]
        data=initial+calls+measure(passive[len(calls):])
        return g,events,work,data
    p,q,u=weights(own),weights(other),weights([])
    g,events,work,data=shop(p)
    lock=json.dumps(g)
    stop=data[:8+len(events)]
    cold,steps,left=restart(p,stop,anchor)
    work.update(rebuilt_count=left)
    work.update(cold_steps=steps,paid=len(events))
    arms=dict(live=g,cut=[240,*g[1:]] if g else None,
              restore=json.loads(lock),cold=cold,no_growth=None)
    ids,n=narrow(ALL,stop)
    arms['random']=GRAPHS[Random('rand'+seed).choice(ids)].tolist() if len(ids) else None
    for name,prior in (('no_bank',u),('swapped',q)):
        arms[name]=restart(prior,stop,anchor)[0]
    arms['library'],work['library_steps']=fixed(data,own,anchor)
    arms['restart16']=restart(p,data,anchor)[0]
    # A second solver starts with all 16 labels at once, last observation first.
    # Allow substantially more independent unlabeled samples for final risk.
    extra=words(Random('extra'+seed),1024,9)
    arms['batch'],work['batch_steps'],_=restart(p,data[::-1],extra)
    curve={}
    for k in (8,12,16):
        group={}
        for name,prior in (('own',p),('swapped',q),('uniform',u)):
            rep,visits,count=restart(prior,data[:k],anchor)
            group[name]=dict(graph=rep,count=count,visits=visits)
        curve[str(k)]=group
    alternatives={}
    for name,prior,blind in (('frozen_buyer',p,True),('uniform',u,False),('wrong_bank',q,False)):
        alt,ev,costs,record=shop(prior,blind)
        alternatives[name]=dict(graph=alt,events=ev,work=costs,paid=len(ev),data=record[8:])
    data+=measure(late)
    # Independent restart at 32 has access to more data than the fixed graph.
    late_graph=restart(p,data,anchor)[0]
    late_batch,work['batch32_steps'],_=restart(p,data[::-1],extra)
    late_fixed,work['library32_steps']=fixed(data,own,anchor)
    assert g==json.loads(lock)
    questions=measure(words(Random('independent-test'+seed),256,9))
    for budget,group in curve.items():
        for v in group.values():
            v['score']=grade(v['graph'],data[:int(budget)],questions)
    scores={}
    programs={}
    for k in (16,32):
        programs[str(k)]=compile_graph(json.loads(lock),readout(g,data[:k]))
        scores[str(k)]={n:grade(a,data[:k],questions) for n,a in arms.items()}
        for v in alternatives.values():
            v[str(k)]=grade(v['graph'],initial+v['data']+data[16:k],questions)
    return dict(history=key,i=i,kind=kind,own=own,other=other,work=work,
                data=data,questions=questions,arms=arms,events=events,programs=programs,
                scores=scores,alternatives=alternatives,curve=curve,
                late={n:dict(graph=x,score=grade(x,data,questions))
                     for n,x in [('batch',late_batch),('restart',late_graph),('library',late_fixed)]},
                cpu_ns=process_time_ns()-start)


if __name__=='__main__':
    key=int(sys.argv[2])
    banks=history(sys.argv[1],key)
    with open(sys.argv[3],'x') as out:
        for i in range(3):
            for kind in KINDS:
                print(json.dumps(case(key,i,kind,*banks),separators=(',',':')),file=out,flush=True)
