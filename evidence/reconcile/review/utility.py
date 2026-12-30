"""Independent practice, shortlisting and paid utility audit for forced exchanges."""
from collections import Counter,defaultdict
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
from itertools import combinations,product
import json
import math
import os
from pathlib import Path
from random import Random
import sys

for var in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
import numpy as np
from lab.exchange import compile_edit
from lab.graph import Program
from lab.integer_batch import run
from reconcile.value import practice as load_examples

LAWS=("direct","range","peak")
LEVEL=np.array([[4,4,4,4],[4,6,4,2],[1,3,5,7]])
MOVES=tuple((a,b,m) for m in (1,2,3) for a,b in combinations(range(9),2))
EXCHANGE=np.array(MOVES)
IDENTITY=list(range(9))
CUT=round(3600*math.log(2.5))


def encode(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def digest(x):
    return sha256(x if isinstance(x,bytes) else encode(x)).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def check(ok,key):
    if not ok:
        raise ValueError(key)


def same(x,y,key):
    check(encode(x)==encode(y),key)


@lru_cache(maxsize=1)
def source():
    fn=ct.CDLL(os.environ["RECONCILE_UTILITY_LIB"]).review_pool
    fn.argtypes=[ct.c_void_p]*4
    fn.restype=ct.c_int
    return fn


def device(i):
    r=Random(3106140+i)
    p,q=r.sample(IDENTITY,9),r.sample(IDENTITY,9)
    if i%4==0:
        return ("direct",IDENTITY,[]),(i//4)%2
    return (LAWS[i%4-1],p,q if i%4>1 else []),r.randrange(2)


def pool(spec,code,g,n):
    law,p,q=spec
    check(sorted(p)==IDENTITY and sorted(q)==([] if law=="direct" else IDENTITY),"wiring")
    local=np.array([LAWS.index(law),*p,*(q or IDENTITY)],np.uint8)
    state=np.array(Random(2706140+g).getstate()[1],np.uint32)
    check(len(state)==625,"MT state length")
    x=np.empty((48,4,9),np.uint8)
    x[:2]=np.arange(2)[:,None,None]*3
    y=np.empty(48,np.uint8)
    y[:2]=[1,0]
    rc=source()(state.ctypes.data,local.ctypes.data,x[2:].ctypes.data,y[2:].ctypes.data)
    check(rc==0,"MT state")
    return x,[[j,int(v)^code] for j,v in enumerate(y[:n])]


def signal(law,a,b):
    return a if law=="direct" else np.abs(a-b) if law=="range" else np.maximum(a,b)


def aligned(spec,x):
    law,p,q=spec
    check(sorted(p)==IDENTITY and sorted(q)==([] if law=="direct" else IDENTITY),"pivot")
    h,a,b,observed=np.asarray(x,np.int64).transpose(1,0,2)
    fst=a[:,p]
    snd=(h if law=="peak" else b)[:,q or IDENTITY]
    hit=signal(law,fst,snd)==observed
    c=LEVEL[LAWS.index(law)][observed]
    return fst,snd,observed,c,hit


def offers(spec,x,tape,bill):
    law=spec[0]
    fst,snd,obs,c,hit=aligned(spec,x)
    a,b,mode=EXCHANGE[:36 if law=="direct" else 108].T
    left=np.where(mode&1,b,a)
    right=np.where(mode&2,b,a)
    u=signal(law,fst[:,left],snd[:,right])==obs[:,a]
    v=signal(law,fst[:,np.where(mode&1,a,b)],snd[:,np.where(mode&2,a,b)])==obs[:,b]
    # Clear denominators. All ordinary linked and unrelated densities have
    # common denominator 80^9 and differ from the pivot in only two factors.
    factors=2*c+48*hit
    A=np.prod(factors,axis=1)
    B=np.prod(5*c,axis=1)
    changed=(A[:,None]//factors[:,a]//factors[:,b])*(2*c[:,a]+48*u)*(2*c[:,b]+48*v)
    yes=[i for i,t in tape[2:] if t==tape[0][1]]
    other=sorted(set(range(48))-set(i for i,_ in tape))
    exact=(np.log(changed[yes]/A[yes,None]).sum(0)
           +np.log((changed[other]+B[other,None])/(A[other,None]+B[other,None])).sum(0))
    # Repeat in published binary64 arithmetic for unrounded input hashes.
    gain=np.log1p(24/c)
    base=(gain*hit).sum(1)-9*np.log(2.5)
    change=((u.astype(int)-hit[:,a])*gain[:,a]+(v.astype(int)-hit[:,b])*gain[:,b]).T
    add=np.logaddexp(0.,base+change)-np.logaddexp(0.,base)
    r=change[:,yes].sum(1)+add[:,other].sum(1)
    check(np.max(np.abs(exact-r))<1.e-10,"relative evidence")
    rank=sorted([j for j in range(len(r)) if r[j]>=-5],key=lambda i:-r[i])
    independent=sorted([j for j in range(len(r)) if exact[j]>=-5],key=lambda i:-exact[i])
    same(sorted(rank),sorted(independent),"eligibility")
    bill.update(tested=len(r),eligible=len(rank),retained=min(6,len(rank)),omitted=max(0,len(rank)-6),
                positive_omitted=sum(int(r[j]>=-math.log(63)) for j in rank[6:]),
                rank_rounding=int(rank!=independent),retained_rounding=int(set(rank[:6])!=set(independent[:6])))
    result=[]
    for j in rank[:6]:
        neighbors=[i for i in range(len(r)) if i!=j and set(MOVES[i][:2])&set(MOVES[j][:2])]
        conflict=float(np.logaddexp.reduce([0.]+[r[i] for i in neighbors]))
        compare=math.log1p(math.fsum(math.exp(float(exact[i])) for i in neighbors))
        check(abs(compare-conflict)<1.e-10,"conflict log mass")
        result.append(dict(id=j,odds=float(r[j]),conflict=conflict,law=law,flags=MOVES[j][2]))
    return len(rank),result


def decision(spec,ix,x):
    law=spec[0]
    fst,snd,b,c,h=aligned(spec,x)
    a,z,kind=MOVES[ix]
    sites=[a,z]
    reverse=[z,a]
    alt=signal(law,fst[:,reverse if kind&1 else sites],snd[:,reverse if kind&2 else sites])==b[:,sites]
    local=c[:,sites]
    old=np.prod(local+24*h[:,sites],axis=1)
    new=np.prod(local+24*alt,axis=1)
    num=np.arange(33)[:,None]
    term=(32-num)*old+num*new
    div=32*np.prod(local,axis=1)
    other=[j for j in IDENTITY if j not in sites]
    points=np.rint(400*np.log((c[:,other]+24*h[:,other])/c[:,other])).astype(int).sum(1)
    calc=points+np.rint(400*np.log(term/div)).astype(int)
    hit=calc>=CUT
    # Share zero deploys the unmodified integer threshold matcher.
    precise=term*np.prod(2*(c[:,other]+24*h[:,other]),axis=1)*4
    threshold=32*np.prod(5*c,axis=1)
    exact=precise>=threshold
    hit[0]=exact[0]
    check(np.array_equal(hit[32],exact[32]),"full-swap rounding")
    return hit,int((hit!=exact).sum())


def graph_check(spec,ix,x,d,bill):
    h,a,c,z=np.asarray(x,np.int64).transpose(1,0,2)
    words=np.column_stack([h,a+4*c+16*z])
    for share in range(33):
        raw=compile_edit(spec,[(ix,share)] if share else []).dump()
        vm=Program.load(raw)
        check(vm.dump()==raw,"D01 reload")
        check(np.array_equal(run(vm,words)[:,-1],d[share]),"D01 threshold")
        bill.update(graphs=1,graph_rows=len(x))


def returns(move,d,y,code):
    same(digest(np.packbits(d).tobytes()),move["prediction"],"full binary panel")
    same(np.count_nonzero(d^d[0],axis=1).tolist(),move["disagreement"],"disagreement counts")
    answer=y^code
    for field,truth in (("net",answer),("shifted",np.r_[answer[-1],answer[:-1]])):
        right=(d.astype(np.int8)^code)==truth
        diff=right.astype(int)-right[0].astype(int)
        same(diff.sum(axis=1).tolist(),move[field],"reward "+field)


def verify(i,row,reported,sample,bill,groups):
    spec,code=device(i)
    pivot=row["pivot"]
    x,tape=pool(spec,code,500000+i,16)
    same(x.tolist(),row["x"],"practice public")
    same(tape,row["paid"],"practice replies")
    same(pivot[0],LAWS[int(np.log(LEVEL[:,x[2:,3]]/16.).sum(axis=(1,2)).argmax())],"practice law")
    n,offers0=offers(pivot,x,tape,bill)
    same([i,n],[reported["i"],reported["eligible"]],"eligibility count")
    selected=reported["selected"]
    basic=[{k:v for k,v in r.items() if k in ("id","flags","odds","law","conflict")} for r in selected]
    same(offers0,basic,"priority or feature")
    if n:same(digest(offers0),reported["before"],"frozen offers")
    fresh,extra=pool(spec,code,700000+i,32)
    inputs=[fresh[2:32]]
    target=[[v^code for j,v in extra[2:]]]
    same(digest([fresh.tolist(),extra]),row["verify"],"first future lock")
    same(inputs[0].tolist(),row["future"],"first future inputs")
    same(target[0],row["labels"],"first future labels")
    bill.update(examples=1,qualified=int(n>0),original_pools=2,original_purchases=48)
    if not n:
        same(reported,dict(i=i,eligible=0,selected=[]),"empty example")
        return
    hashes=[]
    for j in range(15):
        extra,paid=pool(spec,code,1_000_000+i*15+j,32)
        inputs.append(extra[2:32])
        target.append([v^code for _,v in paid[2:]])
        hashes.append(digest([extra.tolist(),paid]))
    same(digest(hashes),reported["paired"],"later locks")
    x=np.vstack(inputs)
    y=np.array(target,dtype=np.int8).ravel()
    bill.update(extra_pools=15,extra_purchases=480,used_label_rows=len(y))
    for move in selected:
        ix=move["id"]
        d,shift=decision(pivot,ix,x)
        returns(move,d,y,code)
        cat=f"{pivot[0]}/{move['flags']}"
        groups[cat].update(curves=1,rounding=shift)
        bill.update(forced_rows=int(d.size),changed_from_float=shift,shares=33,
                    any_gain=int(max(move["net"])>0),any_shifted_gain=int(max(move["shifted"])>0),
                    identical_rewards=int(move["net"]==move["shifted"]),
                    zero_disagreement=int(max(move["disagreement"])==0))
        if (i,ix) in sample:
            graph_check(pivot,ix,x,d,bill)
            groups[cat]["vm_curves"]+=1


def sample_plan(folder):
    # Fixed deterministic strata. First and last retained proposal for each
    # measured law and swap type, irrespective of scores or returns.
    data=defaultdict(list)
    for j in range(500):
        for row in read(folder/f"{j}.json")[0]:
            for offer in row["selected"]:
                data[offer["law"],offer["flags"]].append((row["i"],offer["id"]))
    return {v for seq in data.values() for v in (seq[0],seq[-1])}


def provenance(root):
    for folder in (root/"practice",root/"forced"):
        check({p.name for p in folder.glob("*.json")}=={f"{j}.json" for j in range(500)},"batch panel")
    index=read(root/"practice"/"index")
    forced=read(root/"forced"/"key")
    learned=read(root/"values"/"key")
    check(len(index)==500 and forced["data"]==digest(index),"association to practice")
    for src in (read(root/"practice"/"key"),forced["files"],learned["source"]):
        for path,h in src.items():
            check(Path(path).parts[0] in ("lab","reconcile") and ".." not in Path(path).parts,"source path")
            same(digest(Path(path).read_bytes()),h,"source manifest")
    return index,learned


def learning(records,memory,n):
    x=np.array([[min(max(m["odds"],-5.),5.),m["conflict"],LAWS.index(m["law"]),m["flags"]]
                for m in records],dtype="<f8").reshape(-1,4)
    targets=[np.array([m[field] for m in records],dtype="<i8") for field in ("net","shifted")]
    receipt=dict(offers=len(records))
    for name,a,b in zip(("features","actual","shifted"),[x,*targets],memory[n],strict=True):
        check(a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes(),"memory "+name)
        receipt[name]=digest(a.tobytes())
    return receipt


def inspect(root,progress=None):
    index,learned=provenance(root)
    memory,blocks=load_examples(root)
    same(blocks,learned["blocks"],"forced index")
    check(memory[0] is None and set(memory)=={0,100,1000,10000},"empty prefix")
    sample=sample_plan(root/"forced")
    bill=Counter()
    groups=defaultdict(Counter)
    records=[]
    hashes={"0":dict(offers=0)}
    for j in range(500):
        initial,t0=read(root/"practice"/f"{j}.json")
        reported,t1=read(root/"forced"/f"{j}.json")
        check(len(initial)==len(reported)==20,"block length")
        same(digest(initial),index[j],"practice receipt")
        same(digest(reported),blocks[j],"forcing receipt")
        check(min(t0["time"]+t1["elapsed"])>=0 and min(t0["peak"],t1["peak_kib"])>0,"telemetry fields")
        for k,(row,actual) in enumerate(zip(initial,reported,strict=True)):
            i=20*j+k
            try:
                verify(i,row,actual,sample,bill,groups)
            except Exception as e:
                raise ValueError(i) from e
            records.extend(actual["selected"])
        n=20*(j+1)
        if n in memory:
            hashes[str(n)]=learning(records,memory,n)
        if progress and (j+1)%50==0:
            progress(n,bill["retained"])
    same({k:v["offers"] for k,v in hashes.items()},learned["counts"],"learning counts")
    check(len(sample)*33==bill["graphs"],"VM verification count")
    bill["public_cells"]=(bill["original_pools"]+bill["extra_pools"])*1728
    return dict(checks=bill,strata=dict(groups),practice=digest(index),forced=digest(blocks),
                learning=hashes,graph_sample=sorted(sample))


if __name__=="__main__":
    print(encode(inspect(Path(sys.argv[1]))).decode())
