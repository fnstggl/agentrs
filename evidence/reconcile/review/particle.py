"""Independent replay of the stochastic rival from its saved finite supports."""
import ctypes as ct
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from math import comb,factorial,log
import os
from pathlib import Path
from random import Random
import sys

for name in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np
from lab.linkage import compile_match
from lab.integer_batch import run
from lab.graph import Program
from reconcile.assign import fit
from reconcile.sampling import predict as saved_vector

NAMES=("direct","range","peak")
KINDS=("keep","invert",*NAMES)
BUYERS=("uniform","blind","active")
ID=list(range(9))
LEVELS=np.array([[4,4,4,4],[4,6,4,2],[1,3,5,7]])
CHARGES="direct_states dp_edges draws edge_potentials likelihood_ratios status_gibbs one_mask double_mask resampling sweeps".split()


def encode(x):
    return json.dumps(x,sort_keys=True,allow_nan=False,separators=(",",":")).encode()


def digest(x):
    return sha256(x if isinstance(x,bytes) else encode(x)).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def check(value,why):
    if not value:
        raise ValueError(why)


def same(a,b,why):
    check(encode(a)==encode(b),why)


def near(a,b,why,*,tol=2.e-10):
    check(np.allclose(a,b,rtol=0.,atol=tol),why)


@lru_cache(1)
def kernels():
    lib=ct.CDLL(os.environ['RECONCILE_REVIEW_LIB'])
    ptr=ct.c_void_p
    lib.review_direct.argtypes=[ptr]*4
    lib.review_direct.restype=None
    lib.review_mix.argtypes=[ct.c_int]*2+[ptr]*3+[ct.c_int,ptr,ptr]
    lib.review_mix.restype=None
    return lib


def world(g,k):
    rng=Random(2606140+g)
    p,q=[rng.sample(ID,9) for _ in range(2)]
    if k in ("keep","invert"):
        return ["direct",ID,[]],int(k=="invert")
    return [k,p,q if k!="direct" else []],rng.randrange(2)


def generate(model,code,seed,count):
    k,p,q=model
    rng=Random(seed)
    answers=[]
    rows=[]
    def raw():
        return [rng.randrange(4) for _ in range(27)]
    for _ in range(count):
        same_event=rng.randrange(2)
        a,b=raw(),raw()
        answers.append(code^same_event)
        out=[]
        for j in ID:
            keep=rng.randrange(5)
            src=raw()
            if keep<3:src=a if same_event else b
            v=src[9+p[j]]
            if k=="range":v=abs(v-src[18+q[j]])
            if k=="peak":v=max(v,src[q[j]])
            out.append(v)
        rows.append(a+out)
    return np.array(rows,np.int64).reshape(count,4,9),np.array(answers)


def pack(terms):
    out=[]
    for k,p,q in terms:
        check(k in NAMES and sorted(p)==ID and sorted(q)==([] if k=="direct" else ID),"permutations")
        check(all(type(v) is int for v in p+q),"integer wiring")
        out.append([NAMES.index(k),*p,*(q or ID)])
    return np.array(out,np.uint8)


def mix(support,x,pool=False):
    a=np.ascontiguousarray(x,dtype=np.uint8)
    check(a.ndim==3 and a.shape[1:]==(4,9) and a.max()<=3 and len(support)>0,"support inputs")
    t=pack([s for s,_ in support])
    w=np.array([w for _,w in support],float)
    check(w.shape==(len(t),) and np.all(w>0) and abs(w.sum()-1)<1.e-10,"support weights")
    p=np.empty(len(x))
    d=np.empty((len(t),len(x)),np.uint8)
    kernels().review_mix(len(x),len(t),a.ctypes.data,t.ctypes.data,w.ctypes.data,pool,p.ctypes.data,d.ctypes.data)
    return p,d


def proxy(support):
    rng=np.random.default_rng(9390711)
    cdf=np.cumsum([w for _,w in support])
    source=np.searchsorted(cdf/cdf[-1],rng.random(1024),side="right")
    t=pack([s for s,_ in support])[source]
    a=rng.integers(4,size=(1024,4,9),dtype=np.uint8)
    linked=rng.integers(2,size=1024)
    retain=rng.integers(5,size=(1024,9))
    draw=rng.integers(16,size=(1024,9))
    freq=np.array([np.repeat(np.arange(4),m) for m in LEVELS])
    for j in ID:
        i=np.arange(1024)
        k=t[:,0]
        r=t[:,10+j]
        first=a[i,1,t[:,1+j]].astype(int)
        response=np.choose(k,[first,np.abs(first-a[i,2,r]),np.maximum(first,a[i,0,r])])
        a[:,3,j]=np.where((linked==1)&(retain[:,j]<3),response,freq[k,draw[:,j]])
    return a


def rank(p):
    return sum(factorial(8-i)*sum(x<v for x in p[i+1:]) for i,v in enumerate(p))


def exact_origins(x,z):
    # Enumerate all direct permutations by packed integer counts and products.
    a=np.ascontiguousarray(x,np.uint8)
    y=np.ascontiguousarray(z,np.int8)
    check(a.shape==(46,4,9) and y.shape==(46,),"ordinary reports")
    logs=np.empty(2)
    draws=np.empty(256,np.int32)
    kernels().review_direct(a.ctypes.data,y.ctypes.data,logs.ctypes.data,draws.ctypes.data)
    # Conditional nonlinear initializers from the separate additive assignment DP.
    h,first,last,b=np.asarray(x,dtype=np.int64).transpose(1,0,2)
    for k in (1,2):
        t=np.abs(first[:,:,None]-last[:,None,:]) if k==1 else np.maximum(first[:,:,None],h[:,None,:])
        predicted=t[y==1,None,:,:]
        measured=b[y==1,:,None,None]
        lr=.4+9.6*(predicted==measured)/LEVELS[k][measured]
        table=np.log(lr).sum(axis=0)
        partition=fit(table,True)[3]
        logbase=np.log(LEVELS[k][b]/16).sum()
        logs=np.append(logs,logbase+partition-2*log(factorial(9)))
    return logs,Counter(draws.tolist())


@lru_cache(maxsize=4)
def schedules(u,reset_possible):
    # All attainable (sweeps,resamplings,sum of prefix lengths) receipts.
    result=[set() for _ in range(u+1)]
    result[0].add((0,0,0))
    for t in range(1,u+1):
        for gap in range(1,min(t,4)+1):
            choices=[1] if t<u and gap<4 else [0,1]
            if t==u and not reset_possible:choices=[0]
            for s,r,w in result[t-gap]:
                for inc in choices:
                    result[t].add((s+1,r+inc,w+t))
    return result[-1]


def account(work,z,bill):
    terms=work["parts"]
    check(set(terms)=={"installed","direct","range0","range1","peak0","peak1"},"part list")
    u=int((z<0).sum())
    for key,val in dict(native_seed=9390621,particles=128,underflow_draws=0,
                        paid=48-u,unknown=u,ordinary_links=int((z==1).sum()),
                        proxy_count=1024,proxy_seed=9390711).items():
        same(work[key],val,key)
    for name,stats in terms.items():
        want=dict.fromkeys(CHARGES,0)
        if name in ("installed","direct"):
            if name=="direct":
                want.update(draws=256,direct_states=factorial(9),likelihood_ratios=factorial(9)*46)
            check(stats["log_start"]==stats["lowest_ess"]==stats["final_ess"]==0,"direct schedule")
        else:
            low,final=stats["lowest_ess"],stats["final_ess"]
            s,r=stats["sweeps"],stats["resampling"]
            check(1-1.e-9<=low<=final+1.e-9 and .6*128-1.e-9<=final<=128+1.e-9,"effective size")
            check((low<.6*128)==(r>0),"resample trigger")
            ratios=stats["likelihood_ratios"]
            seq=(s,r,ratios//128-u)
            check(ratios%128==0 and seq in schedules(u,abs(final-128)<1.e-9),"sweep constraints")
            first=int(name.endswith("0"))
            g=128*s
            edges=first*81*comb(16,8)+g*(3*9*2**8+25*comb(8,4))
            want.update(sweeps=s,resampling=r,status_gibbs=g,draws=128,one_mask=3*g,
                        double_mask=first+g,dp_edges=edges,edge_potentials=first*9**3+g*(3*81+125),
                        likelihood_ratios=ratios)
        same({field:stats[field] for field in CHARGES},want,"work counts")
        bill.update(want)
    bill["projection_ratios"]+=work["projection_ratios"]


def evidence(x,z,support,work,bill):
    terms=work["parts"]
    account(work,z,bill)
    check(work["unique"]==len(support)==len({digest(spec) for spec,_ in support}),"coalescing")
    check(work["projection_ratios"]==1070*len(support),"projection count")
    near(max(w for _,w in support),work["largest_weight"],"heaviest atom")
    expected,direct=exact_origins(x,z)
    near([terms[k]["log_evidence"] for k in ("installed","direct")],expected[:2],"direct evidence")
    logw=[*expected[:2]]
    for i,law in enumerate(("range","peak")):
        for j in (0,1):
            item=terms[law+str(j)]
            near(item["log_start"],expected[2+i],"nonlinear start")
            logw.append(item["log_evidence"])
    raw=np.exp(np.array(logw)-max(logw))*np.array([4,2,1,1,1,1])
    raw/=raw.sum()
    sums=raw.reshape(3,2).sum(axis=1)
    obs=[sum(w for (k,p,q),w in support if k==law) for law in NAMES]
    for value in (obs,work["law_mass"]):
        check(np.allclose(value,sums,atol=0,rtol=1.e-9),"law masses")
    check(abs(work["identity_mass"]/raw[0]-1)<1.e-9,"installed mass")
    measured={rank(p):w for (k,p,q),w in support if k=="direct"}
    check(set(measured)==set(direct)|{0},"direct sampled ranks")
    for r,w in measured.items():
        truth=raw[0]*(r==0)+raw[1]*direct[r]/256
        check(abs(w/truth-1)<1.e-8,"direct systematic counts")
    bill.update(starts=2,direct_checks=1,direct_ranks=256,support=len(support))


def point(work,support,bill):
    x=proxy(support)
    p,d=mix(support,x)
    scores=(1-p).mean()+d@(2*p-1)/len(p)
    chosen=int(scores.argmax())
    tied=np.flatnonzero(scores==scores[chosen])
    same(chosen,work["selected"],"compressed argmax")
    near(scores[chosen],work["expected_proxy_accuracy"],"proxy accuracy")
    bill.update(tied_winners=int(len(tied)>1),different_ties=int(np.any(d[tied]!=d[chosen])))
    return support[chosen][0]


def grade(pred,truth,code,oracle,actual):
    decisions=np.asarray(pred,dtype=int)^code
    value=np.where(pred,oracle,1-oracle)
    near(float(value.sum()),actual["expected"],"expected correct")
    near(float((np.maximum(oracle,1-oracle)-value).sum()),actual["regret"],"regret")
    same(int(np.sum(decisions==truth)),actual["hits"],"correct decisions")
    same("".join(map(str,decisions)),actual["decisions"],"decision vector")


def scenario(g,k):
    true,code=world(g,k)
    x,y=generate(true,code,2706140+g,46)
    tests,targets=generate(true,code,2806140+g,512)
    oracle,optimal=mix([[true,1.]],tests)
    return true,code,x,y,tests,targets,oracle,optimal[0]


def case(root,g,k,b,fixture):
    bill=Counter()
    true,code,x,y,tests,targets,oracle,optimal=fixture
    fname=f"{g}-{k}-{b}.json"
    base=read(root/"base"/fname)[0]
    post,timing=read(root/"post"/fname)
    check(set(post)=={"16","32"},"both locks")
    seen=base["paid"]
    full=np.concatenate([np.zeros((1,4,9),int),np.full((1,4,9),3),x])
    labels=np.r_[1-code,code,y]
    same(full.tolist(),base["pool"],"public records")
    check(len(seen)==32 and len({i for i,v in seen})==32 and [i for i,_ in seen[:2]]==[0,1],"paid coverage")
    for j,((i,v),event) in enumerate(zip(seen,base["events"],strict=True)):
        check(type(i) is int and 0<=i<48 and labels[i]==v and i==event["choice"],"valid label")
        same(event["before"],digest([seen[:j],i,event["details"]]),"before acquisition")
    bill.update(records=1,public_cells=int(full.size),paid=len(seen))
    scores=Counter(oracle_hits=int(np.sum((optimal^code)==targets)))
    for cap in (16,32):
        lock=post[str(cap)]
        tape=seen[:cap]
        for receipt in (base["locks"][str(cap)]["prefix"],lock["paid"]):
            same(receipt,digest(tape),"prefix")
        costs=timing[str(cap)]
        check(0<=costs["cpu_sampler"]<=costs["elapsed"][0] and
              0<=costs["cpu_projection"]<=costs["elapsed"][0],"cpu fields")
        work=lock["work"]
        data=lock["posterior"]
        support=data["support"]
        z=np.full(48,-1)
        for i,v in tape:z[i]=v^tape[1][1]
        evidence(x,z[2:],support,work,bill)
        pool,_=mix(support,x,True)
        check(len(data["pool"])==48,"transductive coverage")
        for i,mark in enumerate(data["pool"]):
            if z[i]<0:
                near(pool[i-2],mark,"pool probability",tol=1.e-12)
                bill["unlabelled_predictions"]+=1
            else:
                check(mark is None,"occupied index")
        spec=point(work,support,bill)
        same(spec,lock["spec"],"selected")
        raw=compile_match(spec).dump()
        same([digest(raw.encode()),len(raw.encode())],[lock["raw"],lock["length"]],"D01 program")
        h,a,c,r=tests.transpose(1,0,2)
        stream=np.column_stack((h,a+4*c+16*r))
        pred=run(Program.load(raw),stream)[:,-1]
        _,point_bits=mix([[spec,1]],tests)
        check(np.array_equal(pred,point_bits[0]),"integer likelihood from D01")
        valid=spec[0]==true[0]
        first=sum(i==j for i,j in zip(spec[1],true[1],strict=True))
        second=sum(i==j for i,j in zip(spec[2],true[2])) if valid else 0
        both=(sum(i==j for i,j in zip(zip(*spec[1:]),zip(*true[1:]))) if true[2] else first)
        char=dict(law=int(valid),first=first,second=second,binding=both*int(valid),natural=int(pred.sum()))
        actuals=lock["scores"]
        same(sorted(actuals),["16","32"] if cap==16 else ["32"],"regrade caps")
        for key,row in actuals.items():
            grade(pred,targets,seen[:int(key)][1][1],oracle,row)
            same({j:row[j] for j in char},char,"wiring scores")
            bill["graph_grades"]+=1
        future,_=mix(support,tests)
        # Reproduce the committed float bytes using the shared forward function,
        # then check every value against the integer-density arithmetic above.
        shared=saved_vector(data,tests)
        near(future,shared,"held vector",tol=2.e-12)
        vote=lock["mixture"]
        same(vote["vector"],digest(shared.astype("<f8").tobytes()),"held digest")
        grade(future>=.5,targets,code,oracle,vote)
        near(float(np.mean((future-(targets^code))**2)),vote["brier"],"held Brier")
        scores.update({f"point_{cap}":actuals[str(cap)]["hits"],f"mixture_{cap}":vote["hits"],
                       f"bindings_{cap}":char["binding"],f"law_{cap}":char["law"],
                       f"wire_exact_{cap}":int(char["binding"]==9)})
        bill.update(locks=1,proxy_inputs=1024,graphs=1,held_probabilities=len(future),
                    held_ratios=len(future)*len(support))
    return bill,scores,[fname,digest([base["pool"],seen]),digest(post)]


def provenance(root):
    expected={f"{g}-{k}-{b}.json" for g,k,b in product(range(16),KINDS,BUYERS)}
    for folder in ("base","post"):
        same(sorted(p.name for p in (root/folder).glob("*.json")),sorted(expected),"file panel")
    for b in BUYERS:
        path=root/"base"/(b+".key")
        lock=read(root/"post"/(b+".key"))
        same(digest(path.read_bytes()),lock["data"],"base-source link")
        for files in (read(path),lock["src"]):
            for p,h in files.items():
                check(Path(p).parts[0] in ("lab","reconcile","bookflow") and ".." not in Path(p).parts,
                      "source location")
                same(h,digest(Path(p).read_bytes()),"source receipt")


def summarize(values):
    checks=Counter()
    results=defaultdict(Counter)
    records=[]
    for i,(g,k,b) in enumerate(product(range(16),KINDS,BUYERS)):
        work,scores,receipt=next(values)
        same(receipt[0],f"{g}-{k}-{b}.json","case order")
        checks.update(work)
        results[f"{b}/{k}"].update(scores)
        records.append(receipt)
    check(next(values,None) is None,"extra records")
    return dict(checks=checks,results=dict(results),records=digest(records))


def cases(root):
    for g,k in product(range(16),KINDS):
        data=scenario(g,k)
        for b in BUYERS:
            try:
                yield case(root,g,k,b,data)
            except Exception as fault:
                raise ValueError((g,k,b)) from fault



def diagnostics(root):
    measures=Counter()
    errors=defaultdict(Counter)
    gaps=[]
    for g,b in product(range(16),BUYERS):
        for k in KINDS:
            doc=read(root/"post"/f"{g}-{k}-{b}.json")[0]
            if k=="keep":
                previous=doc
            measures["different_point_bytes"]+=int(doc["16"]["raw"]!=doc["32"]["raw"])
            for cap in ("16","32"):
                lock=doc[cap]
                work=lock["work"]
                if k=="invert":
                    for key in ("spec","raw","posterior","work"):
                        same(lock[key],previous[cap][key],"inverted control")
                    measures["recodings"]+=1
                if k in ("range","peak"):
                    for procedure,grade in (("point",lock["scores"][cap]),("mixture",lock["mixture"])):
                        # Integer micro-units of cumulative conditional regret.
                        errors[f"{b}/{k}"][f"{procedure}_{cap}"]+=round(grade["regret"]*1_000_000)
                measures["largest_below_half"]+=int(work["largest_weight"]<.5)
                for i,name in enumerate(("range","peak"),1):
                    a,c=[work["parts"][name+str(j)]["log_evidence"] for j in (0,1)]
                    gap=abs(a-c)
                    gaps.append(gap)
                    measures["paired_normalizers"]+=1
                    measures["over_one_nat"]+=int(gap>1)
                    if work["law_mass"][i]>.5:
                        measures["dominant_nonlinear"]+=1
                        measures["dominant_over_one_nat"]+=int(gap>1)
    measures["max_gap_micro_nats"]=round(1.e6*max(gaps))
    return dict(diagnostics=measures,regret_micro=dict(errors))


def inspect(root):
    provenance(root)
    return dict(summarize(cases(root)),**diagnostics(root))


if __name__=="__main__":
    print(encode(inspect(Path(sys.argv[1]))).decode())
