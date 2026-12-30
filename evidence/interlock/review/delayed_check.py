"""Internal D09 delayed evidence reconstruction. PYTHONPATH=. from evidence/."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random

import numpy as np

from interlock.review import live_check as v, reader as r

ROOT=Path("interlock")
CHECK=r.check
SPECS=v.SPEC
DESIGN=np.array([[y >> i & 1 for i in range(128)]
                 for y in (r.eval_bits(g,r.design()) for g in r.LIB)],dtype=np.uint8)


def read(name):
    return list(map(json.loads,(ROOT/(name+".jsonl")).read_bytes().splitlines()))


def streams(row):
    h,k,b=key(row)
    seed=v.TAPES[2*(h-20)+b]
    CHECK(seed==row["tape"] and row["paid_per_path"]==320,"tape or charge")
    rng=Random(seed+39104)
    ids=rng.sample(range(128),24)
    unused=rng.sample([x for x in range(128) if x not in ids],8)
    wire=r.bind(h,b)
    def code(xs):
        return [[63*(x>>j&1) for j in range(7)] + [63*(i&1)] for i,x in enumerate(xs)]
    def paid(words):
        return [[w,r.host(wire,k,w)] for w in words]
    common=paid(code(ids))
    neutral=paid(code(unused))
    for w,y in common+neutral:
        CHECK(y==w[-1]%2 and all(r.host(wire,kind,w)==y for kind in ('reset','latch')), "synchrony")
    original=common+paid([r.menu(seed,i)[0] for i in range(16,24)])
    changed=common+paid([r.menu(seed,i)[1] for i in range(16,24)])
    CHECK(row["original"]==original and row["mutation"]==changed[24:],"reply or input")
    first=next((i for i,(w,y) in enumerate(original,1) if w[-1]%2!=y),None)
    CHECK(first==row['first'] and (not first or first>24),"delayed onset")
    return dict(late=original,mutation=changed,old=common[:16]*2,
                suppress=common,neutral=common+neutral,withheld=common[:16])


def weighted(ids,reversed_,prior):
    if ids[0]<6:
        return int(ids[0])
    weights=np.ones(len(ids))
    for j,col in enumerate(prior):
        weights*=np.take(col,SPECS[ids,j])
    votes=DESIGN[ids]^reversed_[:,None].astype(np.uint8)
    risk=((votes-((weights/weights.sum())@votes))**2).sum(1)
    return int(ids[np.argmin(risk)])


@lru_cache(maxsize=6)
def packed(words):
    return v.response(r.bitmap(words),v.ALL)


def infer(data,rank,prior):
    raw=packed(tuple(tuple(w) for w,y in data))
    labels=sum(y<<i for i,(_,y) in enumerate(data))
    snapshots=[]
    post=[]
    work=8*len(r.LIB)
    ids=v.ALL
    bank=[]
    for n in range(8,len(data)+1):
        if n>8:
            work+=len(ids)
        mask=(1<<n)-1
        gold=labels&mask
        # Both labels occur during synchronized commissioning.
        err=(raw^gold)&mask
        ids=v.ALL[(err==0)|(err==mask)]
        CHECK(len(ids)>0,"lost support")
        value=v.rank(ids,raw[ids]&mask,gold,n,rank,bank)
        bank=ids[np.argsort(-value,kind="stable")[:8]].tolist()
        snapshots.append(dict(program=list(r.LIB[bank[0]]),bank=bank,remaining=len(ids),work=work))
        post.append([weighted(ids,err[ids]!=0,prior),len(ids)])
    return snapshots,post,raw,labels


def binding(row):
    h,k,b=key(row)
    recipient=row['recipient']
    binding=r.bind(h,b,True)
    p=int(k=="reset")
    triple=(p,p,0)
    words=r.menu(row['tape'],50)[::4]
    y=r.truth_bits(binding,k,words,True)
    data=[(w,y>>i&1) for i,w in enumerate(words)]
    probe=r.bitmap(words)
    fit=[g for g in r.LIB if g[4:]==triple]
    best=next(g for g in fit if y in (0,255) or r.eval_bits(g,probe) in (y,255^y))
    trees=dict(fragment=list(best),full=[*binding,*triple])
    CHECK(trees==recipient["trees"] and len(fit)*8==recipient["work"],"recipient ranking")
    answers=v.grades(trees,data,binding,k,h,True)
    CHECK(all(recipient[a]==v for a,v in answers.items()),"recipient deployment")
    # Enumerate all host-possible wirings modulo symmetric inputs.
    possibilities=set()
    for j in range(30):
        a,b,c,d=r.bind(j//2,j%2,True)
        possibilities.add((min(a,b),max(a,b),c,d,*triple))
    held=r.judge(h,True)
    bits=r.bitmap(held)
    gold=r.truth_bits(binding,k,held,True)
    all_errors=[]
    witness=None
    for g in sorted(possibilities):
        if r.eval_bits(g,probe)^255==y:
            err=(r.eval_bits(g,bits)^((1<<128)-1))^gold
            all_errors.append(err)
            if err and witness is None:
                witness=[list(g),(err&-err).bit_length()-1]
    CHECK(0 in all_errors and len(all_errors)==recipient["compatible"] and
          len(set(all_errors))==recipient["distinct"] and witness==recipient["witness"],"binding ambiguity")


def key(row):
    return tuple(row[x] for x in ("group","kind","side"))


def verify(row,second,rank,prior):
    h,k,b=key(row)
    branches=streams(row)
    trees,work,posttrees,postwork,traces={},{},{},{},{}
    for arm,data in branches.items():
        snaps,post,raw,y=infer(data,rank,prior)
        if arm=="late":
            prefix=snaps[:17]
            same=post[:17]
            CHECK(v.sha(snaps[8])==row["checkpoint"],"checkpoint")
            trees["frozen"]=snaps[8]["program"]
            work["frozen"]=snaps[8]["work"]
            posttrees["frozen"]=list(r.LIB[post[8][0]])
            for alg in ("pooled","best","conventional","enumerate"):
                trees[alg],work[alg]=v.fresh(raw,y,32,dict(rank=rank),alg)
        n=17 if arm in ("late","mutation","neutral","suppress") else 9
        CHECK(prefix[:n]==snaps[:n] and same[:n]==post[:n],"prefix")
        CHECK(snaps[-1]["remaining"]==row["support"][arm],"support")
        trees[arm]=snaps[-1]["program"]
        work[arm]=snaps[-1]["work"]
        if arm!="withheld":
            traces[arm]=post
            posttrees[arm]=list(r.LIB[post[-1][0]])
            postwork[arm]=work[arm]+DESIGN.size
    CHECK(row["trees"]==trees and row["work"]==work,"first ranking")
    check_output(row,trees,branches["late"])
    binding(row)
    if second is not None:
        # The exact prefix filter above recomputes the survivors from all
        # rows at every step. At 32 this is also the pooled posterior.
        posttrees["batch"]=posttrees["late"]
        postwork["batch"]=len(r.LIB)*160
        CHECK((h,k,b)==key(second) and posttrees==second["trees"] and
              traces==second["trace"] and postwork==second["work"],"second ranking")
        check_output(second,posttrees,branches["late"])


def check_output(row,trees,rows):
    h,k,b=key(row)
    expected=v.grades(trees,rows,r.bind(h,b),k,h)
    CHECK(all(row[n]==a for n,a in expected.items()),"common readout or deployment")


def summary(rows):
    groups={}
    for k in ('latch','reset'):
        block=[r for r in rows if r["kind"]==k]
        d=Counter()
        for z in block:
            d.update(z['score'])
        effects={}
        for arm in ("mutation","suppress","neutral","old"):
            effects[arm]=sum(z["outputs"][arm][2]!=z["outputs"]["late"][2] for z in block)
        groups[k]=dict(correct=d,changed_vs_late=effects)
    return groups


def main():
    raw=(ROOT/"late.jsonl").read_bytes().splitlines(keepends=True)
    hashes=json.loads((ROOT/"stopped.json").read_text())
    CHECK(len(hashes)==6,"group count")
    for j in range(6):
        CHECK(hashes[f"late{20+j}.jsonl"]==sha256(b"".join(raw[4*j:4*j+4])).hexdigest(),"resumed bytes")
    rows=list(map(json.loads,raw))
    expected={(h,k,b) for h,k,b in product(range(20,28),("latch","reset"),range(2))}
    CHECK(len(rows)==32 and set(map(key,rows))==expected,"units")
    ranks={d["history"]:np.array(d["rank"]) for d in read('training')}
    priors={d["group"]:np.array(d["mass"]) for d in read('priors')}
    second=read("postlate")
    index={key(r):r for r in second}
    CHECK(len(second)==32 and set(index)==expected,"postlate units")
    for row in rows:
        h=row["group"]
        verify(row,index[key(row)],ranks[h],priors[h])
    result=dict(first=Counter(str(z["first"]) for z in rows),original=summary(rows),
                changed_support=[key(z) for z in rows if z['support']['neutral']!=z['support']['suppress']],
                recipient_witnesses=sum(z['recipient']['witness'] is not None for z in rows),
                fragment=sum(z['recipient']['score']['fragment'] for z in rows),
                full=sum(z['recipient']['score']['full'] for z in rows))
    result["posterior"]=summary(second)
    print(json.dumps(result,sort_keys=True))


if __name__=="__main__":
    main()
