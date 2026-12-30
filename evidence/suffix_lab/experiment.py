"""Pilot acquisition, fork, frozen graph, fresh child and paired controls."""
from .world import oracle,sample,KINDS
from .algebra import infer,investigate,cut,sham,shortest,consistent
from .grade import grade
from .ordinary import exact,FIX
from collections import Counter
from time import process_time_ns
import json

def measure(seed,kind):
    target=oracle(seed,kind)
    stream=sample(seed)
    start=[(w,target(w)) for w in stream[:8]]
    G,initial,_=infer(start)
    common={}
    for name in ('live','broken','passive'):
        if name=='passive':
            data=start+[(w,target(w)) for w in stream[8:16]]
            log=[]
        else:
            data,log=investigate(start,target,name=='broken')
        # Keep stops separate from the acquisition record. Any remaining
        # allowance receives unrelated common rows for equal-data refits.
        issued=len(data)
        if issued<16:data+=[(w,target(w)) for w in stream[issued:16]]
        assert len(data)==16 and len(set(w for w,y in data))==16
        t=process_time_ns()
        graph,stats,ordinary=infer(data)
        # Distinct restart: reverse all records and discard all search state.
        restart,cold,_=infer(list(reversed(data)))
        severed,edge=cut(graph,data)
        arms=dict(held=graph,rebuild=restart,standard=ordinary,cut=severed,
                  restore=graph,sham=sham(graph),prefix=G,fixed=FIX)
        if kind=='integer':arms['given'],stats['integer_bill']=exact(data)
        assert shortest(arms['held'],arms['sham'],len(graph)**2) is None
        post16=process_time_ns()-t
        longer=data+[(w,target(w)) for w in stream[16:]]
        assert len(set(w for w,y in longer))==32
        revised,update,plain=infer(longer)
        scratch,late,_=infer(list(reversed(longer)))
        full=dict(arms,updated=revised,rebuild=scratch,standard=plain)
        if kind=='integer':full['given'],update['integer_bill']=exact(longer)
        common[name]=dict(issued=issued,paid=longer,log=log,edge=edge,graphs={16:arms,32:full},
                          stats=[stats,cold,update,late],post16_ns=post16)
    W=sample(seed,36,128,'held')
    truth=[target(w) for w in W]
    for name,r in common.items():
        r['scores']={}
        for n in (16,32):
            z=grade(r['graphs'][n],r['paid'][:n],W,truth)
            assert z['held']==z['restore']
            assert all(z['held'][k]==z['sham'][k] for k in ('whole','final','bits_right','head'))
            r['scores'][n]=z
        assert r['scores'][16]['held']['sha']==r['scores'][32]['held']['sha']
    return dict(seed=seed,kind=kind,arms=common)

if __name__=='__main__':
    for seed in range(3100,3108):
        for k in KINDS:
            print(json.dumps(measure(seed,k),separators=(',',':')),flush=True)
