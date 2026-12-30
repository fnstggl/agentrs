"""Return-only verification. Run PYTHONPATH=. python path/optimal_check.py in evidence/."""
from collections import Counter
from itertools import product
from hashlib import sha256
from math import isclose
import json
from pathlib import Path

from inventory.review import reader as ref

check=ref.check
STOCK=range(256)
SLOTS=range(8)
STATIONS=range(5)
WEIGHT=[8817**s.bit_count()*1183**(8-s.bit_count()) for s in STOCK]


def read(file):
    data=Path("inventory",file+".jsonl").read_bytes()
    rows=list(map(json.loads,data.splitlines()))
    index={(r["group"],r["kind"]):r for r in rows}
    check(len(rows)==len(index)==32 and set(index)==set(product(range(20,28),ref.KINDS)),"membership")
    return index,sha256(data).hexdigest()


def enumerate_support(data):
    # Explicit tuples. A world consistent with multiple anchors appears once per anchor.
    candidates=[{m for m in STOCK if m.bit_count()==3} for i in STATIONS]
    for (i,stock,refill),obs in data:
        candidates[i]={m for m in candidates[i]
                       if [int(m&stock==m),int(refill or m&stock==m)]==obs}
    counts=[[0]*256 for i in STATIONS]
    for slot in SLOTS:
        arms=[[x for x in row if x>>slot&1] for row in candidates]
        for world in product(*arms):
            for i,mask in enumerate(world):
                counts[i][mask]+=1
    mass=sum(counts[0])
    check(mass and all(sum(c)==mass for c in counts),"support")
    for row in counts:
        # Subset zeta transform. For each stock, count all present requirements.
        for j in SLOTS:
            flag=1<<j
            for s in STOCK:
                if s&flag:
                    row[s]+=row[s^flag]
    return mass,counts


def compile_digest(decisions):
    # Rebuild the reduced decision graph via address prefixes. Equality of the
    # canonical digest binds all 1,280 decisions, not only the realized goals.
    code=[["input"],["constant",0],["constant",1]]
    incoming=[*STOCK,0,0,0,0,0,*STOCK]
    flags=[]
    for j in SLOTS:
        a=len(code)
        flags.append(a+1)
        code.extend([["read",j],["compare",a,2],["gather",0,[v>>j&1 for v in incoming]],
                     ["select",a+1,2,a+2],["write",j,a+3]])
    ids={}
    def tree(i,j,m):
        if j==8:
            return 1+decisions[i][m]
        no=tree(i,j+1,m)
        yes=tree(i,j+1,m|1<<j)
        if yes==no:
            return yes
        term=("select",flags[j],yes,no)
        if term not in ids:
            ids[term]=len(code)
            code.append(term)
        return ids[term]
    out=1
    for i in STATIONS:
        idx=len(code)
        code.extend([["constant",256+i],["compare",0,idx]])
        code.append(["select",idx+1,tree(i,0,0),out])
        out=len(code)-1
    check(len(code)<=180 and len(code)+8*517<=65536,"size")
    return ref.sha(dict(initial=[0]*8,nodes=code,out=out)),len(code)


def expected(stage,trees,mass,counts):
    optimum=0
    for row in counts:
        optimum+=sum(max(x,mass-x)*w for x,w in zip(row,WEIGHT))
    denom=5*mass*10000**8
    check(set(stage["expected"])==set(trees)|{"optimal"},"comparators")
    for name,value in stage["expected"].items():
        if name=="optimal":
            score=optimum
        else:
            model=trees[name]
            check(not model[5],"mode")
            score=sum((counts[i][s] if model[i]&s==model[i] else mass-counts[i][s])*WEIGHT[s]
                      for i in STATIONS for s in STOCK)
        check(score<=optimum and isclose(score/denom,value,rel_tol=0,abs_tol=2e-14),"objective")


def verify_case(h,item,src,extended):
    spec,flip=ref.law(h,"return")
    design=ref.words(533000+h*2)
    check(not flip,"polarity")
    gold=ref.prediction(spec,design)
    check(set(item["arms"])==set(ref.POLICIES),"policies")
    for policy,stages in item["arms"].items():
        data=src["rows"] if policy=="shared" else src["other"][policy]["data"]
        check(all(ref.answer(spec,k)==obs for k,obs in data),"source")
        check(set(stages)=={"16","32"},"cap")
        visible={}
        for n in (16,32):
            stage=stages[str(n)]
            mass,counts=enumerate_support(data[:n])
            decisions=[[int(2*x>mass) for x in row] for row in counts]
            digest,nodes=compile_digest(decisions)
            check(mass==stage["latent"] and nodes==stage["nodes"] and gold==stage["gold"],"stage")
            bits=sum(decisions[z][a|b|c]<<t for t,(a,_,b,_,c,z) in enumerate(design))
            visible[str(n)]=(nodes,bits,digest,decisions)
            check(set(stage["score"])==set(stage["outputs"])==set(visible),"frozen membership")
            for key,(size,replies,stamp,rule) in visible.items():
                totals=[0,0]
                for (i,stock,full),obs in data[:n]:
                    for s,y in zip((stock,255 if full else stock),obs,strict=True):
                        totals[rule[i][s]]+=2*y-1
                head=[int(v>0) for v in totals]
                check(head==[0,1],"identity head")
                entry=[stamp,head,replies,size*(4*n+128*6)]
                check(stage["outputs"][key]==entry,"graph or prediction")
                check(stage["score"][key]==128-(replies^gold).bit_count(),"score")
            if policy=="shared":
                names=["live","pooled","strong","medoid","solo"]
                if n==32:
                    names+=["revision","strong32","medoid32"]
                trees={k:src["trees"][k] for k in names}
                trees["edited"]=extended["trees"]["expanded"]
                for name in trees:
                    if name=="edited":
                        head=extended["caps"][str(n)]["outputs"]["expanded"][1]
                    else:
                        head=src["caps"][str(n)]["outputs"][name][1]
                    check(head==[0,1],"comparator polarity")
                expected(stage,trees,mass,counts)
            yield policy,n,mass,nodes,stage["score"][str(n)],sum(2*x==mass for row in counts for x in row)


def report():
    src,rows_sha=read("rows")
    extended,extended_sha=read("extended")
    results,optimal_sha=read("optimal")
    stats={}
    for h in range(20,28):
        key=(h,"return")
        for name,n,mass,nodes,score,ties in verify_case(h,results[key],src[key],extended[key]):
            row=stats.setdefault(name+str(n),dict(worlds=0,ties=0,nodes=[],correct=0))
            row["worlds"]+=mass
            row["ties"]+=ties
            row["nodes"].append(nodes)
            row["correct"]+=score
    return dict(sha=[rows_sha,extended_sha,optimal_sha],returns=stats)


if __name__=="__main__":
    print(json.dumps(report(),sort_keys=True))
