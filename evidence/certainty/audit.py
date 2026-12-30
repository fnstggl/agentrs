"""Exhaustive finite-prior diagnostic. One experiment per distinct behavior.
Vectorize shared prefixes. No external tasks, data files or hidden scores.
"""
from lab.certainty import generate,words,responses
from lab.span_vm import freeze,fit,emit,restore,sever
from lab.span_policy import cells,complete
from lab.span_verify import exact,decode
from lab.contrast_panel import run
from lab.graph import check
import numpy as np
import hashlib,time,json,resource
from collections import Counter

def terminal(g,y,w):
    s=0
    for x in w:s=g[s][x]
    return y[s]

def audit():
    start=time.perf_counter()
    t0=time.process_time()
    G,Y,N=generate(4)
    D,_=responses(G,Y,6)
    check(len(np.unique(np.packbits(D,axis=1),axis=0))==len(G))
    check(list(np.bincount(N))==[0,2,24,1028,56014])
    # Blind experiment control = shortest distinct words in heap order
    blind={n:len(np.unique(D[:,:n],axis=0)) for n in (16,32)}
    seen=set()
    digest=hashlib.sha256()
    stats=Counter()
    widths=Counter()
    extra=Counter()
    old=set()
    raw_batch=[]
    expect=[]
    # Exercise actual Program.run in isolated processes on longer strings.
    sentinels=[list(w) for w in ((),(0,),(1,),(1,0,0,1,0,1,1,1,0),(0,0,1,1,1,0,1,0,0,1,1))]
    def flush():
        if not raw_batch:return
        check(run(raw_batch,sentinels)==expect)
        stats['VM_programs']+=len(raw_batch)
        raw_batch.clear()
        expect.clear()
    for r,first in cells(D):
        # Outputs alone identify a prefix cell since the planner is deterministic.
        key=tuple(y for w,y in first)
        check(key not in old)
        old.add(key)
        stats['cells']+=1
        widths[len(r)]+=1
        frozen,access=freeze(G[r].tolist(),Y[r].tolist(),first)
        path=complete(first,access)
        check(len(set(path))==32)
        more=len(set(access)-set(path[:16]))
        extra[more]+=len(r)
        cut,edge=sever(frozen)
        check(restore(cut,edge)==frozen)
        stats['bytes_max']=max(stats['bytes_max'],len(frozen))
        stats['blocks_max']=max(stats['blocks_max'],len(json.loads(frozen)))
        stats['longest_probe']=max(stats['longest_probe'],max(map(len,path)))
        before=emit(frozen,fit(frozen,first)).dump()
        a=decode(before)
        # A completely fresh enumeration of consistent devices may always
        # emit the first at 16. It solves exactly one per transcript.
        # Reconstruct matches by independent table lookup, using packed masks.
        if not seen:
            W=words(6)
            masks=[int.from_bytes(x,'little') for x in np.packbits(D.T,axis=-1,bitorder='little')]
        mask=(1<<len(G))-1
        for w,b in first:
            m=masks[W.index(w)]
            mask &= m if b else ~m
        check(mask.bit_count()==len(r) and all((mask>>int(i))&1 for i in r))
        stats['restart_exact16']+=1
        answers=set()
        for i in r:
            check(i not in seen)
            seen.add(i)
            g=G[i].tolist()
            y=Y[i].tolist()
            rows=[(w,terminal(g,y,w)) for w in path]
            check(rows[:16]==first)
            # Every early group gets a fixed, shared continuation plan.
            label=tuple(b for w,b in rows)
            check(label not in answers)
            answers.add(label)
            stats['restart_exact32']+=1
            stats['presses']+=sum(map(len,path))
            stats['exact16']+=int(exact(a,g,y) is None)
            # Refit from blank with just the frozen object and data.
            h=fit(frozen,rows)
            after=emit(frozen,h).dump()
            b=decode(after)
            check([x[0] for x in a]==[x[0] for x in b])
            check(exact(b,g,y) is None)
            stats['exact32']+=1
            if edge is not None:
                severed=emit(cut,h).dump()
                c=decode(severed)
                check(sum(u!=v for (e,_),(f,_) in zip(c,b) for u,v in zip(e,f))==1)
                check([x[1] for x in b]==[x[1] for x in c])
                stats['cuttable']+=1
                witness=exact(c,g,y)
                if witness is not None:
                    stats['cut_fails']+=1
                    from lab.graph import Program
                    check(Program.load(severed).run(witness+(0,))[-1]!=terminal(g,y,witness))
                repaired=restore(cut,edge)
                check(emit(repaired,h).dump()==after)
                stats['restored']+=1
            raw_batch.append(after)
            expect.append([terminal(g,y,w) for w in sentinels])
            digest.update(json.dumps([int(i),rows,frozen,before,after,edge],separators=(',',':')).encode()+b'\n')
            if len(raw_batch)>=1000:flush()
        if stats['cells']%5000==0:print(stats['cells'],len(seen),flush=True)
    flush()
    check(len(G)==len(seen)==stats['exact32']==stats['VM_programs'])
    return dict(stats=stats,blind_exact_ceiling=blind,width_histogram=widths,extra_rank_by_device=extra,
                digest=digest.hexdigest(),wall=time.perf_counter()-start,
                cpu=time.process_time()-t0,children_cpu=sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2]))
if __name__=='__main__':print(json.dumps(audit(),indent=2,sort_keys=True))
