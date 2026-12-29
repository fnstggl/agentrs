"""Precommitted extrapolation test. The actuator and status semantics are
unavailable to the learner, including the evaluator of opposite rotations.
"""
import json,sys,math
from random import Random
import numpy as np
from grow_model import learn,compile_bank
from grow_agent import infer,predictor,export,investigate
from word_agent import deploy_from_arrays
from word_exact import _queue,_compare
from word_eval import suite,grade
from word_software import software


def reverse_rotation(seed,n):
    # Grader only. Compose rotation with itself until exactly one step
    # backwards for every possible fill level. Nothing but actions and
    # observations reaches the researcher.
    t=_queue(seed,n)
    r=Random(seed)
    r.choice((2,3));r.choice((False,True));r.choice((-1,1))
    a=r.sample(range(4),4).index(3)
    g=[row.copy() for row in t["graph"]]
    for i,row in enumerate(g):
        s=i
        for j in range(math.lcm(*range(1,n+1))-1):
            s=t["graph"][s][a]
        row[a]=s
    return dict(graph=g,labels=t["labels"])


def replay_score(b,t,s):
    z=infer(b,t)
    e=export(b,z,t)
    return e,grade(predictor(e,t),s)


def relabel(e,s,permutation):
    # Freeze states and the induced readout partition. Fit the permutation
    # from new traces alone. Complete unobserved assignments by brute force.
    from itertools import permutations
    if e is None:return None
    g=e["graph"]
    cells=e["labels"]
    C=np.zeros((4,4),int)
    for w,y in s[-1]:
        at=0
        for i,a in enumerate(y):
            if i:at=g[at][w[i-1]]
            C[cells[at],permutation[a]]+=1
    best=max(permutations(range(4)),key=lambda p:int(C[np.arange(4),p].sum()))
    rebuilt=dict(graph=g,labels=[best[c] for c in cells])
    return float((predictor(rebuilt,None)(s[0][:96])==permutation[s[1][:96]]).mean())


def trial(banks,kind,limit,seed,run,truth,example):
    b=banks["full"]
    s=suite(run,seed+81000)
    other=Random(seed+9211).sample(range(4),4)
    result={}
    def take(key,bb,t,z):
        e=export(bb,z,t)
        a,h=grade(predictor(e,t),s)
        result[key]=a
        result[key+"_goal"]=h
        if truth is not None:result[key+"_exact"]=int(e is not None and _compare(truth,e)["exact"])
        return e
    t,z,info=investigate(b,run,seed)
    final=take("live",b,t,z)
    result["exported"]=int(final is not None)
    result["survived"]=len(z[0]) if z else 0
    result["fallback"]=int(z is None)
    first=None
    for j in range(1,4):
        e=take(str(8*j),b,t[:j],infer(b,t[:j]))
        if j==1:first=e
    assert export(b,infer(b,t),t)==final
    result["changed"]=int(first!=final)
    result["refit"]=relabel(final,s,np.array(other)) if final else 0.
    result["refit8"]=relabel(first,s,np.array(other)) if first else 0.
    result["structure_gain"]=result["refit"]-result["refit8"] if first and final else 0.
    result["merge"]=grade(predictor(None,t),s)[0]
    if example:
        result["trace"]=[t,info]
        result["program"]=final
    for name in ("blind","swap","random","entropy","alias","recall","early","wrong"):
        mode=name if name in ("blind","swap","random","entropy") else "live"
        bb=banks.get(name,b)
        seq,post,_=investigate(bb,run,seed,mode)
        assert seq[0]==t[0]
        f=take(name,bb,seq,post)
        if name in ("alias","recall","early","wrong"):
            result[name+"_reader"]=replay_score(bb,t,s)[1][0]
        if name=="swap":
            assert seq[1]==t[1]
            result["swap_changed"]=int(seq[2:]!=t[2:])
            assert investigate(b,run,seed)[0]==t
        if name=="random":
            result["passive_merge"]=grade(predictor(None,seq),s)[0]
            rng=np.random.default_rng(seed+9051)
            for j in range(12):
                w=tuple(rng.integers(4,size=8).tolist())
                seq.append((w,run(w)))
                if j in (3,11):
                    size=str(len(seq)*8)
                    result["random"+size]=replay_score(b,seq,s)[1][0]
                    result["merge"+size]=grade(predictor(None,seq),s)[0]
    return result,t,final


def teach(f,seed):
    h,c=learn([f(seed+i,2) for i in range(4)],seed+411)
    early,_=learn([f(seed,2)],seed+411)
    h=tuple(h)
    banks=dict(full=compile_bank(h),alias=compile_bank(h,commit=True),
               early=compile_bank(tuple(early)),recall=compile_bank(h,(2,)))
    log=dict(moves=sum(w["actions"] for w in c),rules=len(h),
             size={k:len(b[0]) if b else 0 for k,b in banks.items()})
    return banks,log


def panel(i,pilot=False):
    base=(41000000 if pilot else 43000000)+i*10000
    if pilot:other=software
    else:from grow_other import other
    q,ql=teach(software,base)
    o,ol=teach(other,base+100)
    q["wrong"]=o["full"]
    o["wrong"]=q["full"]
    out={"i":i,"history":[ql,ol],"rows":{}}
    for kind in ("queue","other"):
        first=kind=="queue"
        domain=software if first else other
        b=q if first else o
        for n in (3,4,5):
            seed=base+300+n+100*(not first)
            problem=domain(seed,n)
            system=_queue(seed,n) if first else None
            r,t,e=trial(b,kind,n,seed+900,problem,system,i==0)
            if first:
                reverse=reverse_rotation(seed,n)
                counter=deploy_from_arrays(reverse["graph"],reverse["labels"])
                twin,z,_=investigate(b["full"],counter,seed+900)
                f=export(b["full"],z,twin)
                r["opposite_exact"]=int(f is not None and _compare(reverse,f)["exact"])
                r["both_exact"]=r["opposite_exact"]*r["live_exact"]
                r["discovered"]=[int(any(counter(w)!=y for w,y in t[:j])) for j in range(1,5)]
                if e and f and r["both_exact"]:assert e!=f
                r["diverge"]=int([w for w,y in t]!=[w for w,y in twin])
            out["rows"][kind+str(n)]=r
    return out


if __name__=="__main__":
    for i in range(int(sys.argv[1]),int(sys.argv[2])):
        print(json.dumps(panel(i,"pilot" in sys.argv),separators=(",",":")),flush=True)
