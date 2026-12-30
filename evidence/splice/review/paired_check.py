"""Offline grading after all test-pair outputs are sealed. No production fitter."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
from random import Random
import subprocess
import tempfile
for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"
import numpy as np
if __package__:
    from . import terminal_check as t
else:
    import terminal_check as t

same,check,sha=t.same,t.check,t.digest
ROOT=Path("splice")
SIGNALS=("true","once","initial","rotate","within","prior")
SEARCH=SIGNALS+("pair","future","pooled")
ARMS=SEARCH+("merge","constant","last","two")
SUFFIXES=[tuple(q) for depth in (1,2) for q in product(range(3),repeat=depth)]


def read(name):
    return json.loads((ROOT/name).read_bytes())


def source(law,index):
    seed=f"splice/test-pair/{law}/{index}"
    rng=Random(seed+"/device")
    if law=="copy":
        roles=[0,1,2]
        rng.shuffle(roles)
        read=rng.choice((lambda x,y:x,lambda x,y:y,lambda x,y:x==y,lambda x,y:x*y))
        polarity=rng.randrange(2)
        reset=rng.randrange(4)
        def update(state,j):
            x,y=divmod(state,2)
            return (2*(1-x)+y,3*x,0)[roles[j]]
        transitions=[update(v,j) for v in range(4) for j in range(3)]
        bits=[polarity^int(read(*divmod(v,2))) for v in range(4)]
    else:
        n=int(law[-1])
        reset=0
        transitions=[rng.randint(0,n-1) for _ in range(3*n)]
        bits=[rng.randint(0,1) for _ in range(n)]
    def answer(word):
        v=reset
        for j in word:
            v=transitions[3*v+j]
        return bits[v]
    rng=Random(seed+"/words")
    initial=[(j,) for j in rng.sample((0,1,2),3)]
    def fresh(low,high):
        return tuple(rng.choice((0,1,2)) for _ in range(rng.randint(low,high)))
    while len(initial)<32:
        if len(initial)%2:
            q=rng.choice([w for w in initial if len(w)<=7])+(rng.randrange(3),)
        else:
            q=fresh(2,8)
        if q not in initial:
            initial.append(q)
    goals=[]
    while len(goals)<64:
        q=fresh(2,8) if len(goals)<32 else fresh(9,14)
        if q not in initial and q not in goals:
            goals.append(q)
    rename=lambda s:reset if s==0 else 0 if s==reset else s
    ref=[rename(transitions[3*rename(s)+x]) for s in range(len(bits)) for x in range(3)]
    decoder=[bits[rename(v)] for v in range(len(bits))]
    return [[w,answer(w)] for w in initial],goals,list(map(answer,goals)),ref,decoder




def sealed():
    inventory=read("selection.json")
    same([r[:2] for r in inventory],[(k,i) for k in t.LAWS for i in range(32)],"coverage")
    check(all(len(r)==4 for r in inventory),"two caps")
    return inventory


def oracle(fixtures):
    with tempfile.TemporaryDirectory() as work:
        exe=Path(work)/"aggregate"
        cpp=Path(t.__file__).with_name("bit_sum.cpp")
        subprocess.run(["g++","-std=c++17","-O3",cpp,"-o",exe],env=dict(os.environ,TMPDIR=work),check=True)
        by=[]
        for n in (16,32):
            raw=t.marginals([(rows[:n],q) for rows,q in fixtures],exe)
            out=[list(map(int,b.split())) for b in raw.splitlines()]
            check(len(out)==192 and all(len(v)==65 for v in out),"posterior rows")
            by.append(list(zip(out[::2],out[1::2])))
        return list(zip(*by))


def check_votes(actual,expected,truth,total):
    vectors={}
    for i,row in enumerate(expected,3):
        n,*votes=row
        hist=[[n-v,v] for v in votes]
        text="".join(str(int(2*v>n)) for v in votes) if n else None
        rec=actual[str(i)]
        same((rec["count"],rec["sha"],rec["pred"]),(n,sha(hist),text),"exact bin counts")
        vectors[str(i)]=text
    a,b=expected
    mix=[p*(4**12*16)+q*(3**9*8) for p,q in zip(a,b,strict=True)]
    text="".join(str(int(2*v>mix[0])) for v in mix[1:]) if mix[0] else None
    same(text,actual["mix"],"mixture vote")
    vectors["mix"]=text
    for k,x in vectors.items():
        total[k+"_answered"]+=int(x is not None)
        if x is not None:
            total[k+"_hits"]+=sum(int(v)==y for v,y in zip(x,truth,strict=True))


    return {k:None if value is None else sum(int(v)==y for v,y in zip(value,truth,strict=True))
            for k,value in vectors.items()}


def forecasts(rows,ref,bits,rec,prior,meter,records):
    words,labels=zip(*rows)
    known=dict(rows)
    # A conflict is visible only when the same suffix was observed on both
    # histories. The local mask tests the empty suffix and lengths one and two.
    seen=[[known.get(w+q) for q in [(),*SUFFIXES]] for w in words]
    allowed=np.zeros((len(rows),len(rows)),bool)
    for i in range(len(rows)):
        for j in range(i):
            valid=not any(x is not None and y is not None and x!=y for x,y in zip(seen[i],seen[j]))
            allowed[i,j]=allowed[j,i]=valid
    same(allowed.astype(int).tolist(),rec["mask"],"eligible pairs")
    pairs=np.tril(allowed,-1)
    flat=[w+q for w in words for q in SUFFIXES]
    novel=np.array([w not in known for w in flat]).reshape(len(rows),12)
    targets=np.array([bits[t.step(ref,w)] for w in flat]).reshape(len(rows),12)
    disagreements=(targets[:,None,:]!=targets[None,:,:]).any(axis=2)
    # Check the suffix horizon against all reachable futures with a direct
    # product traversal on the evaluator. Never supplied to a model.
    endpoints=[t.step(ref,w) for w in words]
    @lru_cache(None)
    def diff(x,y):
        queue=[(x,y)]
        for u,v in queue:
            if bits[u]!=bits[v]:
                return True
            for token in range(3):
                nxt=(ref[3*u+token],ref[3*v+token])
                if nxt not in queue:
                    queue.append(nxt)
        return False
    for i,j in zip(*np.where(pairs)):
        check(diff(endpoints[i],endpoints[j])==disagreements[i,j],"short distinguishing horizon")
    meter.update(pairs=int(pairs.sum()),different=int(disagreements[pairs].sum()),
                 suffixes=int(novel.sum()),unique_unpaid=len(set(flat)-set(known)))
    same((records["suffix"],records["pairs"],records["distinct"]),
         (int(novel.sum()),int(pairs.sum()),int(disagreements[pairs].sum())),"reported mask counts")
    priord,priorx,priorn,priory=prior
    mu=priory/priorn
    if labels[0]:
        mu=1-mu
    result={}
    same(sorted(rec["signals"]),sorted(SIGNALS),"signals")
    for name in SIGNALS:
        y,p=map(lambda x:np.array(x,dtype=float),rec["signals"][name])
        check(y.shape==targets.shape and p.shape==pairs.shape and np.all((0<=y)&(y<=1)) and
              np.all((0<=p)&(p<=1)),"forecast type")
        if name=="prior":
            check((p==priorx/priord).all() and (y==mu).all(),"prior probability")
        pair_sse=float(np.square(p[pairs]-disagreements[pairs]).sum())
        future_sse=float(np.square(y[novel]-targets[novel]).sum())
        check(np.allclose(records["error"][name],[future_sse,pair_sse],rtol=0,atol=1e-11),"squared errors")
        meter[name+"_pair_sse"]+=pair_sse
        meter[name+"_future_sse"]+=future_sse
        result[name]=((1-2*p)*pairs/max(1,int(pairs.sum())),(2*y-1)*novel/max(1,int(novel.sum())))
    u,v=result["true"]
    result.update(pair=(u,np.zeros_like(v)),future=(np.zeros_like(u),v))
    return result


@lru_cache(maxsize=20000)
def parse(code):
    check(type(code) is str and 3<=len(code)<=48 and len(code)%3==0,"table length")
    table=tuple(int(x,16) for x in code)
    check(min(table)>=0 and max(table)<len(table)//3,"return value")
    return table


@lru_cache(maxsize=60000)
def language(table,head):
    # A nonempty query observes the destination's bit. Treat each edge
    # as emitting that bit, including edges from the initial state. The
    # initial state's own bit is hidden until some edge enters it.
    n=len(head)
    classes=(0,)*n
    for _ in range(n):
        labels={}
        expanded=[]
        for i in range(n):
            key=tuple((head[v],classes[v]) for v in table[3*i:3*i+3])
            expanded.append(labels.setdefault(key,len(labels)))
        if tuple(expanded)==classes:
            break
        classes=tuple(expanded)
    reached=[classes[0]]
    result=[]
    for c in reached:
        i=classes.index(c)
        for v in table[3*i:3*i+3]:
            nxt=classes[v]
            if nxt not in reached:
                reached.append(nxt)
            result.append((head[v],reached.index(nxt)))
    return tuple(result)


def compiled(code):
    if code is None:
        return None
    q=list(parse(code))
    if len(q)==3:
        q.extend([0,0,0])
    obj=dict(initial=[0],nodes=[["input"],["read",0],["affine",1,3,0],["combine",2,0],
             ["gather",3,q],["write",0,4]],out=4)
    return t.canonical(obj)


def execute(code,words):
    from lab.graph import Program
    raw=compiled(code)
    p=Program.load(raw.decode())
    check(p.dump().encode()==raw,"D01 reload")
    return [p.run(w)[-1] for w in words]


def candidates(rec):
    banks=rec["bank"]
    same(sorted(banks),sorted(ARMS),"program families")
    for name,seq in (("constant","000"),("last","012"*3),("two","012345678"*3)):
        same(banks[name]["pool"],[seq],"static")
    distinct={}
    for name in ARMS:
        item=banks[name]
        pool=item["pool"]
        if name in SEARCH:
            work=item["work"]
            check(len(pool)==work["full"] and work["tested"]==1+work["proposals"] and
                  all(len(x)<=12 for x in pool),"search receipt")
        else:
            check(len(pool)<=1,"single output")
        for code in pool:
            distinct.setdefault(code,len(distinct))
        digest=sha256(compiled(pool[0])).hexdigest() if pool else None
        same(digest,item["export"],"selected bytes")
    op=np.zeros((len(distinct),48),dtype=int)
    for code,i in distinct.items():
        q=parse(code)
        op[i,:len(q)]=q
    return distinct,op


def play(op,words):
    ix=np.arange(len(op))
    def walk(q):
        s=np.zeros(len(op),int)
        for u in q:
            s=op[ix,3*s+u]
        return s
    return np.stack([walk(q) for q in words],axis=1)


def heads(dest,bits):
    vote=np.zeros((len(dest),16),dtype=int)
    freq=np.zeros_like(vote)
    ix=np.arange(len(dest))
    for j,y in enumerate(bits):
        vote[ix,dest[:,j]]+=2*y-1
        freq[ix,dest[:,j]]+=1
    fallback=int(sum(bits)*2>len(bits))
    return np.where(freq>0,vote>0,fallback)


def rank(op,dest,head,advantages):
    # Summation order follows the archived score commitment. One-event
    # futures are interleaved with their three two-event extensions.
    samecost,impact=advantages
    n,m=dest.shape
    index=np.arange(n)
    sums=np.zeros(n)
    for j in range(m):
        s=dest[:,j]
        for l in range(j):
            if samecost[j,l]:
                sums+=samecost[j,l]*(s==dest[:,l])
        for x in range(3):
            at=op[index,3*s+x]
            sums+=impact[j,x]*(2*head[index,at]-1)
            for y in range(3):
                nxt=op[index,3*at+y]
                sums+=impact[j,3+3*x+y]*(2*head[index,nxt]-1)
    return sums


def ordering(name,record,op,dest,head,ix,advantages):
    if name not in advantages:
        return
    arr=rank(op[ix],dest[ix],head[ix],advantages[name])
    same(sha256(arr.astype("<f8").tobytes()).hexdigest(),record["score"],"pool scores "+name)
    same(record["best"],float(arr[0]) if len(arr) else None,"selected score")
    ordered=list(zip(arr,map(len,record["pool"])))
    check(all(a>b or (a==b and n<=m) for (a,n),(b,m) in zip(ordered,ordered[1:])),"pool ordering")


CROSS=("true","prior","pair","future")


def alternative_scores(op,dest,head,advantages):
    # Tie decisions use an independent vector expression at 12 decimals.
    # Evaluate all competing choices on precisely the same pool.
    ix=np.arange(len(op))[:,None]
    join=dest[:,:,None]==dest[:,None,:]
    values={}
    for name in ("true","prior"):
        p,b=advantages[name]
        equal=(join*p).reshape(len(op),-1).sum(-1)
        future=np.zeros(len(op))
        for j,w in enumerate(SUFFIXES):
            cur=dest
            for symbol in w:
                cur=op[ix,3*cur+symbol]
            future+=((2*head[ix,cur]-1)*b[:,j]).sum(-1)
        values[name]=equal+future
        if name=="true":
            values.update(pair=equal,future=future)
    return values


def compare_grade(name,rec,ix,tally,distinct,expected,alt,all_scores,bill):
    bank=rec["bank"][name]
    pool=bank["pool"]
    if not len(pool):
        empty=dict(hits=0,late=0,full=0,best=0,classes=0,pick=None,
                   cross={m:0 for m in CROSS} if name in CROSS else {})
        same(expected,empty,"empty penalty")
        return
    if name not in SEARCH:
        return
    count=len(set(pool))
    check(count==len(pool),"duplicate code")
    same((expected["classes"],expected["full"],expected["best"],expected["winners"]),
         (len({distinct[j] for j in ix}),count,int(max(tally[ix])),int((tally[ix]==64).sum())),
         "behavior or hindsight")
    for k,label in (("tried","proposals"),("pruned","pruned"),("invalid","invalid")):
        check(expected[k]==bank["work"][label],"reported search work")
    if name in CROSS:
        lengths=list(map(len,pool))
        for target in CROSS:
            sorted_score=alt[target][ix].round(12)
            winner=0 if target==name else min(range(len(ix)),key=lambda j:(-sorted_score[j],lengths[j],j))
            value=int(tally[ix[winner]])
            check(value==expected["cross"][target],"crossed ranking")
            all_scores["cross_"+target]+=value
            bill["crossed_nonempty"]+=1


def inspect_fit(rec,rows,queries,truth,ref,decoder,prior,summary,law,cap,receipt,reported):
    paid=rows[:cap]
    same(sha(paid),rec["input"],"paid digest")
    m=summary["forecast"].setdefault(f"{law}/{cap}",Counter())
    same((reported["n"],reported["events"],sorted(reported["grades"])),
         (cap,sum(len(q) for q,_ in paid),sorted(ARMS)),"reported coverage")
    benefits=forecasts(paid,ref,decoder,rec,prior,m,reported["error"])
    ip,op=candidates(rec)
    q,y=map(list,zip(*rows))
    states=play(op,q)
    goal_state=play(op,queries)
    early=states[:,:cap]
    head=heads(early,y[:cap])
    failures=(head[np.arange(len(op))[:,None],early]!=y[:cap]).sum(axis=1)
    target=language(tuple(ref),tuple(decoder))
    alternative=alternative_scores(op,early,head,benefits)
    records={}
    used={}
    for name,v in rec["bank"].items():
        pool=v["pool"]
        ix=np.array([ip[c] for c in pool],int)
        if name in (*SEARCH,"merge"):
            check(not failures[ix].any(),"inconsistent hard fit")
            receipt["members_checked"]+=len(ix)
        if name in SEARCH:
            receipt["scored_pools"]+=int(name!="pooled")
            receipt["scored_members"]+=len(ix)*int(name!="pooled")
            ordering(name,v,op,early,head,ix,benefits)
        if len(ix) and pool[0] not in used:
            direct=execute(pool[0],q+queries)
            same(direct,states[ix[0]].tolist()+goal_state[ix[0]].tolist(),"VM states")
            used[pool[0]]=direct
        records[name]=ix
        receipt["exports"]+=1
        receipt["empty_exports"]+=int(not pool)
    receipt["semantic_evaluations"]+=len(used)
    for test in ([16,32] if cap==16 else [32]):
        stage="frozen" if test>cap else str(cap)
        h=heads(states[:,:test],y[:test])
        index=np.arange(len(ip))[:,None]
        pred=h[index,goal_state]
        errors=(h[index,states[:,:test]]!=y[:test]).sum(axis=1)
        hits=(pred==truth)
        total=hits.sum(1)
        distinct=[]
        for c in ip:
            table=parse(c)
            readout=tuple(map(int,h[ip[c],:len(table)//3]))
            distinct.append(language(table,readout))
        for name,ix in records.items():
            z=summary["arms"].setdefault(f"{law}/{stage}/{name}",Counter())
            z.update(cases=1,empty=int(not len(ix)),tables=len(ix))
            pool=rec["bank"][name]["pool"]
            expected=reported["grades"][name]
            if test==cap:
                compare_grade(name,rec,ix,total,distinct,expected,alternative,z,receipt)
            if len(ix):
                unique={distinct[j] for j in ix}
                oracle=int(max(total[ix]))
                j=ix[0]
                actual=int(total[j])
                check(oracle>=actual,"invalid upper bound")
                check(expected["pick"]==pool[0] and expected["hits" if cap==test else "late"]==actual,
                      "reported deployment")
                if cap==32:
                    check(expected["late"]==actual,"rebuilt late score")
                # Independently fit the scalar majority from reloaded terminal states.
                raw=used[pool[0]]
                labels=t.majority(raw[:test],y[:test])
                direct=[labels[k] for k in raw[32:]]
                same(direct,pred[j].tolist(),"majority refit")
                z.update(hits=actual,short=int(hits[j,:32].sum()),long=int(hits[j,32:].sum()),
                         paid_errors=int(errors[j]),perfect=int(actual==64),oracle=oracle,
                         selection_losses=int(oracle>actual),unique_codes=len(set(pool)),behaviors=len(unique),
                         duplicates=len(pool)-len(unique),has_truth=int(target in unique),
                         selected_truth=int(distinct[j]==target))
                receipt["head_checks"]+=1
                receipt["prediction_bits"]+=len(direct)
            receipt["grades"]+=1


def audit(vectors):
    prior=read("purchases.json")["counts"]
    summary=dict(bill=Counter(),arms={},forecast={},votes={})
    for (k,i,*stamps),published,posterior,report in zip(sealed(),read("votes.json"),vectors,
                                                        read("outcomes.json"),strict=True):
        same((k,i),(report["law"],report["index"]),"outcome identity")
        rows,q,y,ref,head=source(k,i)
        check(len(set([w for w,b in rows]+q))==96,"test separation")
        same((k,i),(published["law"],published["index"]),"case identity")
        for cap,stamp,result,answer,record in zip((16,32),stamps,published["by"],posterior,report["data"],strict=True):
            votes=check_votes(result,answer,y,summary["votes"].setdefault(f"{k}/{cap}",Counter()))
            same(votes,record["votes"],"reported votes")
            label=f"{k}-{i}-{cap}"
            obj=read(f".cache/fits/{label}.json")
            data=obj["results"]
            same((obj["case"],obj["sha"],sha(data)),(label,stamp,stamp),"sealed results")
            inspect_fit(data,rows,q,y,ref,head,prior,summary,k,cap,summary["bill"],record)
            summary["bill"]["sealed_fits"]+=1
    for v in summary["forecast"].values():
        for name in SIGNALS:
            for key,den in (("pair","pairs"),("future","suffixes")):
                raw=name+"_"+key+"_sse"
                v[name+"_"+key+"_mse"]=round(v[raw]/v[den],12)
                v[raw]=round(v[raw],10)
    return summary


if __name__=="__main__":
    ids=sealed()
    paired=oracle([source(k,i)[:2] for k,i,*_ in ids])
    print(t.canonical(audit(paired)).decode())
