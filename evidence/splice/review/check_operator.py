"""Independent tiny-table oracle and differential checks of both return solvers."""
from collections import Counter
from functools import lru_cache
from itertools import product,permutations
import json
from random import Random
from math import comb

from lab.graph import Program
from splice import inverse


def check(ok,why):
    if not ok:
        raise ValueError(why)


def dumps(x):
    return json.dumps(x,separators=(",",":"),sort_keys=True,allow_nan=False)


def same(a,b,why):
    check(dumps(a)==dumps(b),why)


def words(m,depth):
    return [list(w) for k in range(1,depth+1) for w in product(range(m),repeat=k)]


def run(t,m,history,w):
    path=[]
    s=0
    for x in w:
        s=t[m*s+x if history else x]
        path.append(s)
    return path


def class_key(t,k,m,history):
    if not history:
        return tuple(t),1
    # Breadth first. Only entries at reachable states can affect observations.
    reach=[0]
    for i in reach:
        for v in t[m*i:m*i+m]:
            if v not in reach:
                reach.append(v)
    key=tuple(tuple(t[m*i:m*i+m]) if i in reach else None for i in range(k))
    return key,k**((k-len(reach))*m)


@lru_cache(None)
def tables(k,m,memory):
    return tuple(product(range(k),repeat=m*(k if memory else 1)))


@lru_cache(maxsize=300)
def answers(k,m,memory,w):
    return bytes(run(t,m,memory,w)[-1] for t in tables(k,m,memory))


def oracle(k,m,memory,rows,queries):
    bank=tables(k,m,memory)
    active=list(range(len(bank)))
    for w,y in rows:
        out=answers(k,m,memory,tuple(w))
        active=[i for i in active if out[i]==y]
    predictions=[]
    for w in queries:
        freq=[0]*k
        output=answers(k,m,memory,tuple(w))
        for i in active:
            freq[output[i]]+=1
        predictions.append(freq)
    return [bank[i] for i in active],predictions


def behavior_count(k,m):
    """Count named reachable transition structures and a query lower bound."""
    accessible={}
    for s in range(1,k+1):
        accessible[s]=s**(s*m)-sum(comb(s-1,r-1)*accessible[r]*s**((s-r)*m)
                                    for r in range(1,s))
    total=sum(comb(k-1,r-1)*accessible[r] for r in accessible)
    bound=next(i for i in range(k*m+1) if k**i>=total)
    return total,bound


def classes(k,m,memory):
    # Cross-check reachable-row equivalence by signatures on all short words.
    held=words(m,k)
    images=[answers(k,m,memory,tuple(q)) for q in held]
    rows=tables(k,m,memory)
    from splice.access import equivalent_count,reconstruct
    weights=Counter()
    tokens={}
    mult={}
    for i,t in enumerate(rows):
        image=bytes(v[i] for v in images)
        key,n=class_key(t,k,m,memory)
        check(equivalent_count(t,k,m,memory)==n,"reported behavior class size")
        if memory:
            asked=[]
            def answer(q):
                y=run(t,m,True,q)[-1]
                asked.append([q,y])
                return y
            candidate,log=reconstruct(k,m,answer)
            check(log==asked and len(log)==m*sum(x is not None for x in key)
                  and all(1<=len(w)<=k for w,y in log),"reconstruction cost")
            check(class_key(candidate,k,m,True)==(key,n),"reconstructed behavior")
        check(tokens.setdefault(image,key)==key,"short separator absent")
        weights[key]+=1
        mult[key]=n
    check(weights==mult and len(tokens)==len(weights) and sum(weights.values())==len(rows),"behavioral class size")
    total,bound=behavior_count(k,m) if memory else (k**m,m)
    check(total==len(tokens) and bound==(k if memory else 1)*m,"decision tree bound")
    return dict(tables=len(rows),behaviors=len(weights),worst_case_queries=bound,multiplicities=sorted(Counter(mult.values()).items()))


@lru_cache(None)
def executable(k,m,history,t):
    # Build the expected byte stream without the application emitter.
    if history:
        nodes=[["input"],["read",0],["affine",1,m,0],["combine",2,0],["gather",3,t],["write",0,4]]
        init,out=[0],4
    else:
        nodes=[["input"],["gather",0,t]]
        init,out=[],1
    expected=dumps(dict(initial=init,nodes=nodes,out=out))
    value=inverse.build(list(t),k,m,history)
    check(value.dump()==expected,"unexpected bytecode")
    check(Program.load(expected).dump()==expected,"reload")
    return Program.load(expected)


def verify(r,k,m,history,rows,queries,actual,forecast,bill,order=None,ordered=False):
    check(r["complete"] is True,"default limit inadequate")
    check(type(r["count"]) is int and r["count"]==len(actual),"completion count")
    same(r["forecasts"],forecast,"terminal histogram")
    bill.update(solves=1,rows=len(rows),forecasts=len(queries),empty=int(not actual),
                unique=int(len(actual)==1),total_completions=len(actual))
    if not actual:
        check(r["witness"] is None,"spurious witness")
        return
    t=r["witness"]
    check(type(t) is list and all(type(x) is int for x in t) and tuple(t) in actual,"witness not feasible")
    if ordered:
        rank=range(len(t)) if order is None else order
        first=min(actual,key=lambda z:tuple(z[i] for i in rank))
        same(t,first,"ordered rank zero")
    key,n=class_key(t,k,m,history)
    agreed=all(class_key(other,k,m,history)[0]==key for other in actual)
    check(agreed==(len(actual)==n),"behavioral uniqueness")
    bill.update(behavior_unique=int(agreed),hidden_aliases=int(agreed and n>1))
    vm=executable(k,m,history,tuple(t))
    for q,y in rows:
        check(vm.run(q)[-1]==y,"paid execution")
    for q in queries:
        check(vm.run(q)==run(t,m,history,q),"intermediate D01 state")


def corpus(k,m,history):
    n=m*(k if history else 1)
    rng=Random(83072+100*k+10*m+int(history))
    if k==m==2:
        small=words(2,2)
        held=words(2,3)+[[0,1,0,0,1],[0]]
        for labels in product((-1,0,1),repeat=len(small)):
            rows=[[w,y] for w,y in zip(small,labels) if y>=0]
            yield rows,held,(None,list(reversed(range(n))))
    for _ in range(3):
        t=[rng.randrange(k) for _ in range(n)]
        tests=words(m,min(k,3))+[[0],[0,0],[0]*9,[m-1,0,m-1]]
        obs=[]
        for j in range(5):
            q=[rng.randrange(m) for _ in range(j+1)]
            obs.append([q,run(t,m,history,q)[-1]])
        order=rng.sample(range(n),k=n)
        for j in (0,1,3,5):
            yield obs[:j],tests,(None,order)
        w,y=obs[0]
        for v in (y,(y+1)%k):
            # Contradictions can be followed by more paid evidence.
            yield obs[:1]+[[w,v]]+obs[1:],tests,(None,order)
    if (k,m,history)==(2,2,True):
        for rows in ([[[0,0],0]],[[[1],1],[[1,0],0],[[0,0],1]],[[[0],0],[[1],0]]):
            yield rows,[[0],[0,0],[0,0,0]],list(map(list,permutations(range(4))))
    if (k,m,history)==(2,3,True):
        yield [[[0,1,2],0]],words(3,3),(None,[5,4,3,2,1,0])
    if (k,m)==(2,1):
        yield [[[0]*256,0]],[[0]*255,[0]*256],(None,)
        yield [],[],(None,)


def special():
    cases={}
    held=[[0],[0,0],[0,0,0]]
    for name,rows in (("correlation",[[[0,0],0]]),
                      ("unreachable",[[[0],0],[[1],0]]),
                      ("repeated_conflict",[[[1],1],[[1,0],0],[[0,0],1]])):
        legal,f=oracle(2,2,True,rows,held)
        cases[name]=dict(count=len(legal),forecasts=f,behaviors=len({class_key(t,2,2,True)[0] for t in legal}))
    legal,_=oracle(2,2,True,[[[0,0],0]],[])
    check({(t[0],t[2]) for t in legal}=={(0,0),(0,1),(1,0)},"unary domains")
    legal,_=oracle(2,3,True,[[[0,1,2],0]],[])
    projections=sorted(set((t[0],t[4],t[5]) for t in legal))
    same(projections,list(product((0,1),repeat=3))[:-1],"pairwise domains")
    cases["triple"]=dict(count=len(legal),projections=projections)
    return cases


def stepwise():
    # Check update semantics, exact rank enumeration and identity replay.
    rows=[[[0,0],0],[[1],1],[[1,0],0],[[0,0],1],[[1],1]]
    queries=words(2,3)
    audits=0
    for history in (False,True):
        for order in permutations(range(4 if history else 2)):
            b=inverse.Belief(2,2,history,order=list(order))
            for i in range(len(rows)+1):
                models,f=oracle(2,2,history,rows[:i],queries)
                check(b.count()==len(models) and b.meter()["observed"]==i,"prefix count")
                same([b.forecast(q) for q in queries],f,"prefix forecasts")
                ranked=sorted(models,key=lambda t:tuple(t[j] for j in order))
                exact=set(models)
                for t in tables(2,2,history):
                    check(b.space.includes(b.root,t)==(t in exact),"membership")
                for j,t in enumerate(ranked):
                    found,vm=b.export(j)
                    same(t,found,"rank")
                    check(vm.dump()==executable(2,2,history,t).dump(),"program")
                audits+=1
                if i<len(rows):
                    q,y=rows[i]
                    expected=oracle(2,2,history,rows[:i],[q])[1][0]
                    same(b.observe(q,y),expected,"forecast before update")
            left=b.log[:3]
            mutated=inverse.Belief(2,2,history,order=list(order))
            for j,(q,y) in enumerate(rows):
                mutated.observe(q,1-y if j>=3 else y)
            same(left,mutated.log[:3],"later observations leaked into prefix")
    return audits


def separation(k,m,history,rows,models,queries,forecast):
    from splice.access import separator
    b=inverse.Belief(k,m,history)
    for w,y in rows:
        b.observe(w,y)
    if not models:
        try:
            separator(b)
        except ValueError:
            return "rejected"
        raise ValueError("separator accepted an inconsistent belief")
    found=separator(b)
    informative=[q for q,f in zip(queries,forecast) if sum(v>0 for v in f)>1]
    if not informative:
        check(found is None,"spurious separator")
        return "equivalent"
    q,left,right=found
    check(len(q)==min(map(len,informative)) and tuple(left) in models and tuple(right) in models,
          "separator length or witnesses")
    check(run(left,m,history,q)[-1]!=run(right,m,history,q)[-1],"not a separator")
    return "separated"


def bounded(solve):
    rows=[[[0,1],1],[[1,0],0]]
    hold=[[1,0,1,1],[0,0]]
    good,hist=oracle(3,2,True,rows,hold)
    stopped=[]
    for limit in (1,2,8,64,512,4096,2000000):
        out=solve(3,2,rows,hold,limit=limit)
        if out["complete"]:
            verify(out,3,2,True,rows,hold,good,hist,Counter())
        else:
            same([out[k] for k in ("count","forecasts")],[None]*2,"censored result")
            if out["witness"] is not None:
                check(type(out["witness"]) is list and tuple(out["witness"]) in good,"partial witness")
            stopped.append(limit)
    check(1 in stopped and 2000000 not in stopped,"work limit")
    return stopped


def audit(cold=None):
    reports={}
    checked={}
    counts=Counter()
    rejection=Counter()
    for k,m,history in product((2,3),(1,2,3),(False,True)):
        reports[f"{k}/{m}/{int(history)}"]=classes(k,m,history)
        for rows,held,orders in corpus(k,m,history):
            source=dumps([rows,held])
            legal,expected=oracle(k,m,history,rows,held)
            counts.update(transcripts=1,input_rows=len(rows),contradictory=int(not legal),
                          contradictory_rows=len(rows) if not legal else 0)
            if all(w in held for w in words(m,k)):
                rejection[separation(k,m,history,rows,legal,held,expected)]+=1
            for order in orders:
                r=inverse.solve(k,m,rows,held,memory=history,order=order)
                item=checked.setdefault("diagram",Counter())
                verify(r,k,m,history,rows,held,legal,expected,item,order,True)
                words_in=[q for q,y in rows]+held
                frames=sum(map(len,words_in)) if history else len(words_in)
                same((r["work"]["observed"],r["work"]["frames"]),(len(rows),frames),"paid rows or history")
            if cold:
                r=cold(k,m,rows,held,memory=history)
                verify(r,k,m,history,rows,held,legal,expected,checked.setdefault("cold",Counter()))
                stats=r["stats"]
                reduce=lambda w:tuple(w if history else w[-1:])
                obs={(reduce(w),y) for w,y in rows}
                fresh=set(map(reduce,held))-{w for w,_ in obs}
                same((stats["rows"],stats["queries"],stats["reduced_rows"],stats["independent_forecasts"]),
                     (len(rows),len(held),len(obs),len(fresh)),"cold rows")
                check(stats["visits"]==stats["observation_nodes"]+stats["forecast_nodes"]
                      and stats["visits"]<=stats["limit"] and not stats["capped"],"cold work")
            check(dumps([rows,held])==source,"caller arguments mutated")
    caps={"diagram":bounded(inverse.solve)}
    if cold:
        caps["cold"]=bounded(cold)
    bound={}
    for k,m in ((2,3),(3,3),(3,4),(4,4),(4,6),(5,5)):
        total,lower=behavior_count(k,m)
        check(k**(k*m-1)<total<=k**(k*m) and lower==k*m,"access bound")
        bound[f"{k}/{m}"]=dict(behaviors=total,worst_case_queries=lower)
    return dict(coverage=counts,calls=checked,examples=special(),classes=reports,stepwise=stepwise(),
                trial_bounds=bound,
                separators=rejection,stopped=caps)


if __name__=="__main__":
    from splice.cold import solve
    print(dumps(audit(solve)))
