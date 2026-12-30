"""Real CPU service requests on the common information-policy stream."""
import json
import time
import resource
import sys

import numpy as np
from lab.induce_register import update, select, fresh, compile_vm
from lab.interlock import all_programs, simulate, scores, Program, check, refit
from .host import Device,offers
from .study import TMP, PRIOR, GROUPS, collect, ordered
from work.route import canonical, commit_once

MODES = ('retained','remove','cache','pooled','sufficient','replay')


def service(transcript, rank, requests, mode, goals):
    """Advance to requested prefixes only. No grader or responses on future words."""
    tic=time.process_time_ns()
    g=all_programs()
    bank=[]
    pool=np.arange(len(g))
    processed=0
    replies=[]
    preds=None
    tested=stored=rejects=0
    # A fixed label orientation after k=8 is not assumed. Keep both
    # possibilities until ruled out. The simple solver has no neural state.
    viable=np.ones((len(g),2),dtype=bool)
    for n in requests:
        prefix=transcript[:n]
        if mode=='pooled':
            i,w,left=fresh(prefix,rank)
            prog=g[i]
            tested+=w
            rejects+=len(g)-left
        elif mode=='replay':
            r=ordered(prefix,rank)[n]
            prog=r['program']
            tested+=r['work']
            rejects+=len(g)-r['remaining']
        elif mode=='sufficient':
            before=pool
            values=simulate(g[pool],[w for w,_ in prefix[processed:]])
            y=np.array([y for w,y in prefix[processed:]])
            tested+=values.size
            viable[pool,0] &= (values==y).all(1)
            viable[pool,1] &= (values!=y).all(1)
            pool=pool[viable[pool].any(1)]
            rejects+=len(before)-len(pool)
            prog=g[pool[0]]
            stored=max(stored,viable.nbytes+pool.nbytes)
        else:
            points=range(max(processed+1,8),n+1) if mode!='cache' else [n]
            for k in points:
                part=prefix[processed:k]
                a=simulate(g[pool],[w for w,_ in part])
                tested+=a.size
                preds=a if preds is None else np.column_stack([preds,a])
                count=len(pool)
                pool,_,priority,preds,e=update(preds,[y for _,y in prefix[:k]],pool,rank,bank)
                check(e==0)
                rejects+=count-len(pool)
                selected=select(pool,priority)
                bank=selected if mode=='retained' else []
                prog=g[selected[0]]
                stored=max(stored,preds.nbytes+pool.nbytes+len(canonical(bank)))
                processed=k
        processed=n
        raw=compile_vm(prog)
        vm=Program.load(raw)
        bits=np.array([vm.run(x)[-1] for x,y in prefix])
        head=refit(bits,np.array([y for x,y in prefix]))
        prediction=[head[vm.run(w)[-1]] for w in goals]
        replies.append(dict(n=n,cpu_ns=time.process_time_ns()-tic,serialized=len(raw),
                            measured=tested,rejects=rejects,stored=stored,
                            bits=sum(int(b)<<i for i,b in enumerate(prediction))))
        check(tested<=10_000_000 and stored<64_000_000)
    return replies


def diagnostic(r):
    h,k,b=r['group'],r['kind'],r['side']
    d=Device(h,k,b)
    rank=np.array(PRIOR[h]['rank'])
    # Rebuild the previously acquired paid data, no new information.
    import random
    rng=random.Random(918652+r['tape'])
    ws=[[rng.choice([0,63]) for _ in range(7)]+[63*(j%2)] for j in range(8)]
    rows=list(zip(ws,r['replies'][:8]))
    rows += [(offers(r['tape'],j)[i],y) for j,(i,y) in enumerate(r['own']['information']['tape'])]
    check(all(d.answer(x)==y for x,y in rows))
    goals=d.test()
    gold=sum(d.answer(w)<<i for i,w in enumerate(goals))
    out={}
    for name,points in [('multi',[8,12,16,24,32]),('final',[32])]:
        out[name]={}
        order=list(MODES)
        random.Random(182+h*2+b).shuffle(order)
        for mode in order:
            result=service(rows,rank,points,mode,goals)
            for item in result:
                item['correct']=128-(gold^item['bits']).bit_count()
            out[name][mode]=result
        for a,b0 in (('retained','replay'),('cache','pooled'),('remove','pooled')):
            check([x['bits'] for x in out[name][a]]==[x['bits'] for x in out[name][b0]])
    return dict(group=h,kind=k,side=b,units=320,peak=resource.getrusage(0).ru_maxrss,**out)


if __name__=='__main__':
    for h in map(int,sys.argv[1:]):
        check(h in GROUPS)
        p=TMP/f'service{h}.jsonl'
        if not p.exists():
            recorded=list(map(json.loads,(TMP/f'{h}.jsonl').read_text().splitlines()))
            commit_once(p,b''.join(canonical(diagnostic(r))+b'\n' for r in recorded))
        print(h,flush=True)
