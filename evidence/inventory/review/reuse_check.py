"""Anonymous topology and fresh recipient verification. Run with PYTHONPATH=. from evidence/."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import permutations,product
import json
from pathlib import Path
from random import Random

import numpy as np

from inventory.review import reader as r

CHECK=r.check
ALL=(1<<128)-1
KEYS=list(product(range(20,28),r.KINDS))
DESIGN=r.words(8857)


def records(name):
    data=Path("inventory", name+".jsonl").read_bytes()
    rows=list(map(json.loads,data.splitlines()))
    obj={(z["group"],z["kind"]):z for z in rows}
    CHECK(len(rows)==len(obj)==len(KEYS) and set(obj)==set(KEYS),"membership")
    return obj,sha256(data).hexdigest()


@lru_cache(None)
def pattern(spec):
    # Encode unused equipment too. Canonical station order is the minimum of
    # all permutations. Sorting columns within each candidate removes slot IDs.
    cols=[tuple(x>>i&1 for x in spec[:5]) for i in range(8)]
    return min(sorted(sum(c[k]<<j for j,k in enumerate(p)) for c in cols) for p in permutations(range(5)))


def exported(spec):
    return None if tuple(spec[:5])==r.OLD[:5] else [pattern(tuple(spec)),spec[5]]


def recipient(h,k,related):
    if k in ("keep","flip"):
        CHECK(not related,"control scope")
        return list(r.OLD),int(k=="keep")
    direct=r.law(h,k)[0]
    if related:
        rng=Random(972000+h)
        dest=rng.sample(range(8),8)
        rows=rng.sample(direct[:5],5)
        shifted=[sum(1<<dest[i] for i in range(8) if m>>i&1) for m in rows]
        result=shifted+[direct[5]]
        CHECK(pattern(tuple(result))==pattern(direct),"recipient relabeling")
    else:
        rng=Random(56001+3*h)
        common=rng.randrange(8)
        others=sorted(set(range(8))-{common})
        result=[(1<<common)+sum(1<<i for i in rng.sample(others,2)) for _ in range(5)]+[direct[5]]
    return result,1


def paid(spec,flip):
    data=[]
    for i in range(8):
        if i<2:
            q=[0,255*i,1-i]
        else:
            forecast=r.forecasts(r.posterior(data,True))
            score=(forecast**2).sum(2)
            tied=np.argwhere(score<=score.min()+1.e-12)
            q=[*tied[(i-2)%len(tied)].tolist(),0]
        data.append([q,r.answer(spec,q,flip)])
    CHECK(data[1][1]==[1^flip,(1-spec[5])^flip],"known mode")
    return data


def tasks(h,shift=False):
    rng=Random(925103+h if shift else 533001+2*h)
    design=[]
    while len(design)<128:
        job=[]
        for p in (.72,)+((.55 if shift else .35),)*3:
            job.append(sum(1<<i for i in range(8) if rng.random()<p))
            job.append(rng.randrange(5))
        if job not in design:
            design.append(job)
    return design


def predict(spec,design):
    mask=0
    for i,job in enumerate(design):
        bins=0
        for amount,slot in zip(job[::2],job[1::2]):
            bins|=amount
            need=spec[slot]
            ok=(bins&need)==need
            if ok and spec[5]:
                bins-=need
        mask|=int(ok)<<i
    return mask


def deliver(spec,data,design):
    votes=[[],[]]
    for q,labels in data:
        for raw,actual in zip(r.answer(spec,q),labels):
            votes[raw].append(actual)
    head=[int(2*sum(v)>len(v)) for v in votes]
    output=predict(spec,design)
    bits=(output if head[1] else 0)|((output^ALL) if head[0] else 0)
    nodes=63+2*(1+spec[5])*sum(m.bit_count() for m in spec[:5])
    return [r.graph(tuple(spec)),head,bits,nodes*(4*len(data)+8*len(design))]


@lru_cache(None)
def possibilities(columns):
    rng=np.random.default_rng(82705)
    station=np.argsort(rng.random((4096,5)),axis=1)
    slots=np.argsort(rng.random((4096,8)),axis=1)
    masks=np.zeros_like(station)
    for j,col in enumerate(columns):
        masks |= ((col>>station)&1)<<slots[:,j,None]
    return masks


def binding(f,data):
    if f is None:
        posterior=r.posterior(data,True)
        choices=r.draws(posterior)
        winner=r.OLD if posterior[1][-1] else choices[r.medoid(choices,DESIGN)]
        return list(winner),49152,0
    cols,mode=f
    masks=possibilities(tuple(cols))
    flip=data[0][1][0]
    errors=np.zeros(len(masks),int)
    for (i,m,refill),(a,b) in data:
        success=(masks[:,i]&m)==masks[:,i]
        errors+=success!=(a^flip)
        errors+=np.where(refill,1,success*(1-mode))!=(b^flip)
    ix=np.flatnonzero(errors==errors.min())[:128]
    choices=[[*masks[i].tolist(),mode] for i in ix]
    winner=choices[r.medoid(choices,DESIGN)]
    CHECK(exported(winner)==f,"topology preservation")
    return winner,4096*len(data)+384*len(ix),int(errors.min())


@lru_cache(None)
def masks_by_permutation(mask):
    # Exclusive to the evaluator. Return all 8! renamings of a single row.
    slots=masks_by_permutation.slots
    return sum(1<<slots[:,i] for i in range(8) if mask>>i&1)


masks_by_permutation.slots=np.array(list(permutations(range(8))),dtype=np.int16)


def possible(fragment,data):
    columns,mode=fragment
    flip=data[0][1][0]
    # For each recipient station and donor station, mark the slot permutations
    # explaining all their observations. Intersect the five chosen sets.
    masks=[sum(((x>>j)&1)<<i for i,x in enumerate(columns)) for j in range(5)]
    compatible=[]
    for station in range(5):
        positive=[]
        for mask in masks:
            values=masks_by_permutation(mask)
            valid=np.ones(len(values),bool)
            for (i,stock,refill),labels in data:
                if i==station:
                    ok=(stock&values)==values
                    valid&=ok==(labels[0]^flip)
                    valid&=np.where(refill,True,ok&(not mode))==(labels[1]^flip)
            positive.append(int.from_bytes(np.packbits(valid),'little'))
        compatible.append(positive)
    return any(compatible[0][a]&compatible[1][b]&compatible[2][c]&compatible[3][d]&compatible[4][e]
               for a,b,c,d,e in permutations(range(5)))


def verify_arm(row,data,fs,spec,flip,goals,summary):
    CHECK(row["charge"]==112 and data==row["data"],"paid path")
    CHECK(row["fragments"]==fs,"donor")
    gold=predict(spec,goals)^(ALL if flip else 0)
    CHECK(row["gold"]==gold,"held labels")
    trees={"deleted":list(r.OLD)}
    work={}
    for arm,f in fs.items():
        trees[arm],work[arm],err=binding(f,data)
        summary[arm+"_no_sample_fit"]+=int(err>0)
        if err>0 and f is not None:
            summary[arm+"_no_possible_fit"]+=int(not possible(f,data))
    CHECK(trees==row["trees"] and work==row["work"],"binding selection or bill")
    outputs={name:deliver(tree,data,goals) for name,tree in trees.items()}
    scores={name:128-(out[2]^gold).bit_count() for name,out in outputs.items()}
    CHECK(row["outputs"]==outputs and row["score"]==scores,"graph, readout or delivery")
    CHECK(outputs["restore"]==outputs["intact"],"restoration")
    summary.update(scores)
    summary["wrong_same_misleading"]+=fs["wrong"]==fs["misleading"]
    summary["donor_equals_true"]+=fs["intact"]==exported(spec)
    distinct=r.distinct(r.posterior(data,True))
    summary["support_min"]=min(summary.get("support_min",distinct),distinct)
    summary["support_max"]=max(summary.get("support_max",distinct),distinct)


def verify(rows,donors,extended=False):
    result={}
    for (h,k) in KEYS:
        rec=rows[h,k]
        options=("independent","related") if k in r.KINDS[:2] else ("independent",)
        if extended:
            options=(options[-1],)
            rec={options[0]:rec["reuse"]}
        else:
            CHECK(set(rec)==set(options)|{"group","kind","cpu","child"},"conditions")
        main=exported(donors[h,k])
        other=exported(donors[h,"return" if k=="spend" else "spend"])
        wrong=[main[0],main[1]^1] if main else None
        fs=dict(intact=main,restore=main,wrong=wrong,empty=None,misleading=other)
        for stream in options:
            spec,flip=recipient(h,k,stream=="related")
            data=paid(spec,flip)
            goals=tasks(h)
            bucket=result.setdefault(stream+"_"+k,Counter())
            verify_arm(rec[stream],data,fs,spec,flip,goals,bucket)
    return result


def main():
    raw,s=records("rows")
    rows,h=records("reuse")
    donors={k:v["trees"]["live"] for k,v in raw.items()}
    for k,tree in donors.items():
        CHECK(r.graph(tuple(tree))==raw[k]["caps"]["16"]["outputs"]["live"][0],"frozen source")
    result=dict(hashes=[s,h],summary=verify(rows,donors))
    extended,f=records("extended")
    trees={k:v["trees"]["expanded"] for k,v in extended.items()}
    for k,tree in trees.items():
        for n in ("16","32"):
            CHECK(r.graph(tuple(tree))==extended[k]["caps"][n]["outputs"]["expanded"][0],"expanded source")
    result.update(extended=verify(extended,trees,True),extended_hash=f)
    print(json.dumps(result,sort_keys=True))


if __name__=="__main__":
    main()
