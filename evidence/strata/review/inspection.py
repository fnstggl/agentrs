"""Independent strip acquisition and empirical posterior ranking checks."""
from collections import Counter
import base64
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
import json
import lzma
import os
from pathlib import Path
from random import Random
import subprocess
import tempfile
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np


ROOT = Path("strata")
KINDS = ("dose","recovery","keep","code")
BUYERS = ("passive","coded","active")
OLD = [[5]*16,[5]*16,0]
TRIALS = 192**48


def require(ok,why):
    if not ok:
        raise ValueError(why)


def canonical(x):
    return json.dumps(x,separators=(",",":"),sort_keys=True,allow_nan=False).encode()


def sha(x):
    return sha256(x if isinstance(x,bytes) else canonical(x)).hexdigest()


def same(x,y,why):
    require(canonical(x)==canonical(y),why)


def records():
    data = []
    manifest = []
    for h in range(8):
        path = ROOT/f"pilot-{h}.xz.b64"
        blob = path.read_bytes()
        manifest.append(f"{sha(blob)}  strata/{path.name}\n")
        payload = lzma.decompress(base64.b64decode(blob.strip(),validate=True))
        block = [json.loads(r) for r in payload.splitlines()]
        require(payload==b"".join(canonical(r)+b"\n" for r in block),"archive shape")
        same([(r["group"],r["kind"]) for r in block],[(h,k) for k in KINDS],"case coverage")
        data.extend(block)
    require("".join(manifest)==(ROOT/"pilot.sha256").read_text(),"archive digest")
    return data


def shared_sampler():
    # The empirical particle generator is replayed, not independently reinvented.
    source = (ROOT/"pooled.cpp").read_bytes()
    require(sha(source)=="5f31529a2ab2c9f81646b5191330282ed367990417a26f16439bf28bfbb4bad6","sampler source")
    with tempfile.TemporaryDirectory() as work:
        lib = Path(work)/"pool.so"
        subprocess.run(["g++","-std=c++17","-O3","-march=native","-fPIC","-shared","-x","c++","-","-o",lib],
                       input=source,check=True,env=dict(os.environ,TMPDIR=work))
        fn = ct.CDLL(str(lib)).pooled_fit
        fn.argtypes = [ct.POINTER(ct.c_uint8),ct.c_int,ct.c_int,ct.POINTER(ct.c_uint8),
                       ct.POINTER(ct.c_double),ct.POINTER(ct.c_longlong)]
        fn.restype = ct.c_int
    fields = ("populations size stages particles proposals changed accepted crossed crossed_ok "
              "scored cells exchange resampled unique exact minimum reach limits retained predictions").split()
    @lru_cache(512)
    def collect(data,fast):
        n = len(data)//33
        inp = (ct.c_uint8*len(data)).from_buffer_copy(data)
        out = (ct.c_uint8*(33*256))()
        weights = (ct.c_double*256)()
        charges = (ct.c_longlong*len(fields))()
        size = fn(inp,n,int(fast),out,weights,charges)
        require(1<=size<=(96 if fast else 256),"particle count")
        programs = [[out[k:k+16],out[k+16:k+32],out[k+32]] for k in range(0,size*33,33)]
        w = list(weights[:size])
        s = dict(zip(fields,charges))
        s.update(rows=n,fast=fast,unresolved=bool(s["minimum"]),capped=bool(s["limits"]),
                 compressed=s["unique"]>size,readings_scored=2*n*s["scored"],
                 mode1_mass=sum(p for z,p in zip(programs,w) if z[2]),effective=1./sum(v*v for v in w))
        return programs,w,s
    def call(rows,fast):
        data = bytes(v for word,y in rows for v in [*word,y])
        require(len(data)==33*len(rows) and 1<=len(rows)<=32,"particle input")
        return collect(data,fast)
    return call


def mask(spec):
    lo,hi,m=spec
    for curve in (lo,hi):
        require(len(curve)==16 and all(type(x) is int and 0<=x<12 for x in curve)
                and all(abs(x-y)<=1 for x,y in zip(curve,curve[1:])),"illegal walk")
    require(type(m) is int and m in (0,1),"mode")
    return sum(((((7<<a)|(7<<b))>>1)&4095)<<(12*i) for i,(a,b) in enumerate(zip(lo,hi)))


def table(masks):
    raw=b"".join(v.to_bytes(25,"little") for v in masks)
    return np.unpackbits(np.frombuffer(raw,np.uint8),bitorder="little").reshape(-1,200)[:,:193].view(bool)


def count(sites,q):
    hits=sites[:,q]
    dose=hits.sum(-1,dtype=np.int32)
    hits[:,:,1:] &= ~hits[:,:,:-1]
    return dose,hits.sum(-1,dtype=np.int32)


def predict(bank,q):
    pair=count(table(map(mask,bank)),q)
    return np.where(np.asarray([g[2] for g in bank])[:,None],pair[1],pair[0])


def reading(spec,word):
    a,b,m=spec
    bits=0
    for i,j in enumerate(word):
        x,y=divmod(j,12)
        if x<16 and min(abs(a[x]-y),abs(b[x]-y))<2:
            bits |= 1<<i
    return (bits & ~(bits<<1) if m else bits).bit_count()


def score(pred,y):
    return ((pred-y)**2).sum(-1)


def check_bank(observed,bank,mass,stats,fast):
    n=stats["retained"]
    require(n==len(bank)==len(mass)<= (96 if fast else 256),"support size")
    require(min(mass)>=0 and abs(sum(mass)-1)<1e-10,"particle mass")
    keys={(mask(g),g[2]):p for g,p in zip(bank,mass)}
    require(len(keys)==n,"merged support")
    q,y=zip(*observed)
    if all(192 in t for w in q for t in zip(w,w[1:])):
        for (x,m),p in keys.items():
            require(keys[x,1-m]==p,"mode balance")
    require((score(predict(bank,q),y)==stats["minimum"]).all(),"retained fit")
    s=stats
    require((s["populations"],s["size"])==((2,512) if fast else (8,1536))
            and s["particles"]==s["size"]*s["populations"]
            and s["reach"]+s["limits"]==s["populations"]
            and s["scored"]==s["particles"]+s["changed"]+2*s["crossed"]
            and s["stages"]*s["size"]==s["resampled"]
            and s["resampled"]*(10 if fast else 18)==s["proposals"]
            and bool(s["exact"])==(s["minimum"]==0),"sample charges")


@lru_cache(None)
def matching(a,b,c,m,k,n=48):
    # A base-2**width integer packs a histogram of D+t where D is the
    # difference in accumulated readings after t pulses. Each coefficient
    # has at most 192**n possibilities. The four previous hit flags give
    # four histograms. Every transition shifts by 1 plus the count change.
    width=(192**n).bit_length()
    x,y,z,w=1,0,0,0
    for _ in range(n):
        x,y,z,w=(((x+y+z+w)<<width)*(192-a-b-c),
                 (((x+z)<<(2*width))+((y+w)<<((2-m)*width)))*a,
                 ((x+y)+((z+w)<<(k*width)))*b,
                 ((x<<width)+(y<<((1-m)*width))+(z<<((1+k)*width))+(w<<((1+k-m)*width)))*c)
    return ((x+y+z+w)>>(width*n))&((1<<width)-1)


def rank(bank,mass):
    # Interpret the reported doubles as dyadic rationals.
    parts=[p.as_integer_ratio() for p in mass]
    base=max(b for a,b in parts)
    weights=[u*(base//v) for u,v in parts]
    masks=list(map(mask,bank))
    scores=[v*TRIALS for v in weights]
    signatures=set()
    for i,j in combinations(range(len(bank)),2):
        v,t=masks[i],masks[j]
        a,b,c=(v&~t).bit_count(),(t&~v).bit_count(),(v&t).bit_count()
        m,k=bank[i][2],bank[j][2]
        if (m,a)>(k,b):
            a,b,m,k=b,a,k,m
        signature=(a,b,c if m or k else 0,m,k)
        signatures.add(signature)
        hits=matching(*signature)
        scores[i]+=hits*weights[j]
        scores[j]+=hits*weights[i]
    return scores,base*TRIALS,len(signatures)


def medoid(bank,mass,native,fit):
    scores,den,u=rank(bank,mass)
    select=fit["solver"]["selected"]
    require(type(select) is int and 0<=select<len(bank),"selected index")
    same(bank[select],fit["raw"]["pooled"],"selected program")
    p=scores[select]/den
    reported=fit["solver"]["agreement"]
    gap=abs(p-reported)
    require(gap<1e-12,"agreement")
    require(scores[select]==max(scores),"suboptimal particle")
    s=dict(native,predictions=len(bank)*(len(bank)-1)//2,signatures=u,
           selected=select,agreement=reported)
    same(s,fit["solver"],"fit counters")
    return float(gap),scores.count(max(scores))


def path(rng):
    p=[rng.randint(0,11)]
    for _ in range(15):
        p.append(max(0,min(11,p[-1]+rng.choice((-1,0,1)))))
    return p


def source(h,k):
    rng=Random(47218060+h)
    return ([path(rng),path(rng),int(k=="recovery")] if k in KINDS[:2] else OLD,
            int(k=="code"))


def stream(h,key,n,width=32):
    r=Random(f"strip/{h}/{key}")
    return [[r.randrange(192) for _ in range(width)] for _ in range(n)]


def encode(q,reps=(1,2,4,8),blank=True):
    word=[]
    for v,k in zip(q,reps,strict=True):
        word += ([v,192] if blank else [v])*int(k)
    require(len(word)<=32,"word length")
    return word+[192]*(32-len(word))


def menu(n,passive,coded,bank,mass):
    rng=np.random.default_rng(898327+n)
    proposals=[coded,passive]
    draw=lambda width:rng.integers(192,size=(96,width)).tolist()
    proposals+=draw(32)
    proposals+=[encode(q) for q in draw(4)]
    proposals+=[encode(q,rng.permutation([1,2,4,8,16]),False) for q in draw(5)]
    proposals+=[encode(q,(1,1,2,2,4,4,8,10),False) for q in draw(8)]
    p=np.array(mass)
    flags=table(map(mask,bank))[:,:192].astype(float)
    centered=flags-(p@flags)
    cov=centered.T@(centered*p[:,None])
    variance=cov.diagonal().clip(min=0)
    corr2=(cov*cov/(1e-12+variance[:,None]*variance)).clip(0,1)
    weights=np.repeat([variance+1e-4],96,axis=0)
    chosen=[]
    for _ in range(4):
        cumulative=weights.cumsum(axis=-1)
        samples=rng.random(96)*cumulative[:,-1]
        idx=[v.searchsorted(t) for v,t in zip(cumulative,samples)]
        chosen.append(list(map(int,idx)))
        weights*=.02+(1-corr2[idx])
    proposals+=[encode(q) for q in zip(*chosen)]
    return proposals


def calibrated(rows):
    head=int(rows[0][1]==64)
    norm=[[w,64-y if head else y] for w,y in rows]
    return norm,head,all(reading(OLD,w)==v for w,v in norm)


def choice(b,ledger,passive,coded,call):
    norm,flip,old=calibrated(ledger)
    bank,mass,stats=[OLD],[1.],{}
    if b=="active":
        if not flip:
            bank,mass,stats=call(norm,True)
            check_bank(norm,bank,mass,stats,True)
            if old:
                bank=[*bank,OLD]
                mass=[p/2 for p in mass]+[.5]
        options=menu(len(ledger),passive,coded,bank,mass)
    else:
        options=[passive if b=="passive" else coded]
    pred=predict(bank,options)
    freq=np.zeros((len(options),33))
    idx=np.arange(len(options))
    for y,w in zip(pred,mass,strict=True):
        freq[idx,y]+=w
    gains=-(freq*np.log2(freq.clip(min=1e-120))).sum(axis=1)
    top=int(gains.round(12).argmax())
    return dict(prefix=sha(ledger),head=flip,old=old,stats=stats,bank=sha(bank),
                weights=sha(mass),question=options[top],pick=top,evaluated=pred.size,
                count=len(options),expected=freq[top].tolist(),menu=sha(options),
                forecasts=sha(pred.astype("u1").tobytes()),gains=sha(gains.astype("<f8").tobytes()),
                fixed=float(gains[0]),passive=float(gains[int(len(gains)>1)]),entropy=float(gains[top]))


def transcript(d,h,k,b,ref,flip,call,meter):
    def buy(q):
        y=reading(ref,q)
        return [q,64-y if flip else y]
    starts=stream(h,"start",7,16)
    ledger=[buy([192]*32)]+[buy(encode(q,[1]*16)) for q in starts]
    fixed=[encode(starts[0],[2]*16,False)]+[encode(t) for t in stream(h,"coded",7,4)]
    for passive,coded,saved in zip(stream(h,"passive",8),fixed,d["session"]["log"],strict=True):
        proposal=choice(b,ledger,passive,coded,call)
        q=proposal["question"]
        row=buy(q)
        probability=proposal["expected"][64-row[1] if flip else row[1]]
        same(dict(decision=proposal,prob=probability,seal=sha(proposal)),saved,"acquisition")
        ledger.append(row)
        meter.update(decisions=1,off_support=int(probability==0),
                     menus=proposal["count"],forecasts=proposal["evaluated"])
        s=proposal["stats"]
        if s:
            meter.update(fast=1,capped=int(s["capped"]),unresolved=int(s["unresolved"]),
                         compressed=int(s["compressed"]),retained=s["retained"])
    ledger.extend(map(buy,stream(h,"late",16)))
    same((d["group"],d["kind"],d["buyer"],d["paid"]),(h,k,b,ledger),"purchases")
    return ledger


@lru_cache(None)
def baseline(kind):
    if kind=="library":
        paths=[]
        for anchors in product(range(12),repeat=4):
            if max(abs(a-b) for a,b in zip(anchors,anchors[1:]))<=5:
                curve=[round(a+(b-a)*s/5) for a,b in zip(anchors,anchors[1:]) for s in range(5)]
                curve+=[anchors[-1]]
                paths.append([curve,curve])
    else:
        r=np.random.default_rng(73385944)
        columns=[r.integers(12,size=(8192,2))]
        for _ in range(15):
            columns.append((columns[-1]+r.integers(-1,2,size=(8192,2))).clip(0,11))
        paths=np.stack(columns,axis=2).tolist()
    return paths,table(mask([a,b,0]) for a,b in paths).T.copy()


@lru_cache(None)
def replacements(a,b):
    poss=[[a]]
    for _ in range(4):
        poss=[p+[j] for p in poss for j in range(12) if p[-1] is None or abs(p[-1]-j)<=1]
    return np.asarray([p[1:] for p in poss if b is None or abs(p[-1]-b)<=1])


def descend(init,m,q,y):
    a=np.asarray(init)
    trace=[]
    for starts in ((0,4,8,12),(12,8,4,0)):
        for side in (0,1):
            for i in starts:
                v=a[side]
                alts=replacements(v[i-1] if i else None,v[i+4] if i<12 else None)
                changes=np.tile(v,(len(alts),1))
                changes[:,i:i+4]=alts
                hits=((abs(changes[:,:,None]-np.arange(12))<2) |
                      (abs(a[1-side,:,None]-np.arange(12))<2)).reshape(len(alts),192)
                errors=score(count(np.pad(hits,((0,0),(0,1))),q)[m],y)
                j=int(errors.argmin())
                v[i:i+4]=alts[j]
                trace.append([side,i,len(alts),j,int(errors[j])])
                if errors[j]==0:
                    return a.tolist()+[m],trace
    return a.tolist()+[m],trace


def controls(rows):
    q,y=map(np.array,zip(*rows))
    winners={"start":OLD}
    work={"candidates":0}
    for name in ("library","random"):
        bank,sites=baseline(name)
        loss=np.zeros((len(bank),2),dtype=np.int64)
        for w,target in zip(q,y):
            hit=sites[w]
            runs=hit.copy()
            runs[1:] &= ~hit[:-1]
            for m,counts in enumerate((hit,runs)):
                loss[:,m]+=(counts.sum(axis=0,dtype=np.int32)-target)**2
        j=int(loss.argmin())
        winners[name]=bank[j//2]+[j%2]
        log=[]
        work["candidates"]+=loss.size
        for m in (0,1):
            k=int(loss[:,m].argmin())
            g,trace=descend(bank[k],m,q,y)
            log.append(dict(index=k,loss=int(loss[k,m]),trace=trace))
            work["candidates"]+=sum(step[2] for step in trace)
            final=trace[-1][-1]
            if "best" not in work or final<work["best"]:
                work["best"]=final
                winners["local"]=g
        work[name]=dict(chosen=j,starts=log,size=len(bank))
    return winners,work


def soft_answers(spec,q):
    require(set(spec)=={"scale","field"} and spec["scale"]==240,"soft scale")
    table=np.frombuffer(base64.b64decode(spec["field"],validate=True),np.uint8)
    require(table.size in (193,193**2) and table.max()<=240 and not table[192::193].any(),"table")
    q=np.asarray(q)
    if table.size==193**2:
        q=q+193*np.pad(q[:,:-1],((0,0),(1,0)),constant_values=192)
    return (table[q].sum(axis=-1,dtype=np.int64)+120)//240


def identity(spec):
    return mask(spec),spec[2]


def material_weight(v):
    # Sum over labelled center histories by explicitly branching on the
    # nine equally likely increments. Duplicate clipped moves count twice.
    def sample(a,b):
        return (((7<<a)|(7<<b))>>1)&4095
    dist={(a,b):1 for a,b in product(range(12),repeat=2) if sample(a,b)==v&4095}
    for x in range(1,16):
        need=(v>>(12*x))&4095
        nxt=Counter()
        for (a,b),p in dist.items():
            for u,w in product((a-1,a,a+1),(b-1,b,b+1)):
                i,j=max(0,min(11,u)),max(0,min(11,w))
                if sample(i,j)==need:
                    nxt[i,j]+=p
        dist=nxt
    return sum(dist.values())


def witnesses(arm,norm):
    s=arm["stats"]
    bank=s["witnesses"]
    support=set(map(identity,bank))
    require(s["digest"]==sha(bank) and len(bank)==s["count"]==len(support),"witnesses")
    same([sum(m==i for _,m in support) for i in range(2)],s["by_mode"],"witness modes")
    if bank:
        q,y=zip(*norm)
        require((predict(bank,q)==y).all(),"non-fitting witness")
        weights=[material_weight(mask(g)) for g in bank]
        same(weights,s["weights"],"weight")
        scores,den,_=rank(bank,weights)
        j=max(range(len(bank)),key=lambda i:(scores[i],weights[i]))
        same((j,bank[j],scores[j]/(sum(weights)*den)),
             (s["selected"],arm["spec"],s["agreement"]),"constrained selection")
    else:
        same((arm["spec"],s["selected"],s["agreement"],s["weights"]),(None,None,None,[]),"empty")
    return support


def paid_losses(raw,norm):
    q,y=zip(*norm)
    losses={}
    for name,spec in raw.items():
        if spec is None:
            losses[name]=None
            continue
        pred=soft_answers(spec,q) if isinstance(spec,dict) else predict([spec],q)[0]
        losses[name]=int(score(pred,y))
    return losses


def winners(d,cap,ledger,ref,call,control_cache,meter,raw_counts):
    norm,head,old=calibrated(ledger)
    receipt=(sha(ledger),head,old)
    f=d["fits"][cap]
    same((f["paid"],f["head"],f["keep"]),receipt,"charge")
    key=sha(norm)
    if key not in control_cache:
        control_cache[key]=controls(norm)
    bases,work=control_cache[key]
    same(work,f["control"],"local search")
    bank,mass,s=call(norm,False)
    check_bank(norm,bank,mass,s,False)
    gap,ties=medoid(bank,mass,s,f)
    same(dict(bases,pooled=bank[f["solver"]["selected"]]),f["raw"],"proposals")
    candidates=f["raw"].copy()
    deployment={k:OLD if old else g for k,g in candidates.items()}
    deployment["unprotected"]=candidates["pooled"]
    same(deployment,f["graphs"],"safeguard")
    for method in ("soft","exact"):
        r=d[method]["fits"][cap]
        same((r["paid"],r["head"],r["keep"]),receipt,"auxiliary charge")
        candidates[method]=r["spec"]
        deployment[method]=OLD if old else r["spec"]
        deployment["raw_"+method]=r["spec"]
    errors=paid_losses(candidates,norm)
    for method,error in errors.items():
        raw_counts[method].update(attempts=1,missing=int(error is None),zero=int(error==0),sse=error or 0)
    for method in ("soft","exact"):
        require(d[method]["fits"][cap]["errors"]==errors[method],"raw errors")
    soft=d["soft"]["fits"][cap]["stats"]
    q,y=zip(*norm)
    delta=np.abs(soft_answers(candidates["soft"],q)-y)
    require(soft["paid_absolute"]==delta.sum() and soft["paid_misses"]==np.count_nonzero(delta),"soft readings")
    require(errors["exact"] in (None,0) and errors["pooled"]==s["minimum"] and
            errors["local"]==work["best"] and (errors["start"]==0)==old,"loss")
    for name in ("random","library"):
        require(errors[name]==min(v["loss"] for v in work[name]["starts"]),"baseline")
    arm=d["exact"]["fits"][cap]
    support=witnesses(arm,norm)
    full=arm["stats"]["complete"]
    truth=identity(ref)
    retained=set(map(identity,bank))
    if full:
        require(truth in support and (s["minimum"] or retained<=support),"complete set contradicted")
    hit=truth in retained
    won=truth==identity(candidates["pooled"])
    meter.update(fits=1,retained=len(bank),pairs=len(bank)*(len(bank)-1)//2,
                 signatures=f["solver"]["signatures"],capped=int(s["capped"]),
                 compressed=int(s["compressed"]),unresolved=int(s["unresolved"]),
                 safeguarded=int(old),medoid_ties=int(ties>1),truth_absent=int(not hit),
                 truth_passed_over=int(hit and not won),raw_truth_selected=int(won),
                 exact_witnesses=len(support),declared_complete=int(full))
    return deployment,gap


def goals(h):
    rng=Random(f"strip/{h}/passes")
    uniform=stream(h,"fresh",512,48)
    scans=[[12*i+y for _ in range(3) for i,y in enumerate(path(rng))] for _ in range(512)]
    require(len(set(map(tuple,uniform+scans)))==1024,"duplicate goal")
    return uniform+scans


def grade(g,ref,words,flip,y,entry):
    require(entry["head"]==flip,"orientation")
    if g is None:
        same(entry,dict(hash=None,missing=True,head=flip,iid=[0,48*512],smooth=[0,48*512]),"missing")
        return
    if isinstance(g,dict):
        pred=soft_answers(g,words)
        require("equivalent" not in entry,"soft identity")
    else:
        pred=predict([g],words)[0]
        v,m=identity(g)
        a,b=identity(ref)
        expect=v==a and m==b
        effective=sha([m,[(v>>(i*12))&4095 for i in range(16)]])
        same((expect,effective,m),(entry["equivalent"],entry["effective"],entry["mode"]),"equivalence")
        i=entry["witness"]
        if expect:
            require(i is None,"extra witness")
        else:
            require(type(i) is int and 0<=i<192 and reading(g,[i]*32)!=reading(ref,[i]*32),"separation")
    if flip:
        pred=64-pred
    require(sha(pred.astype("u1").tobytes())==entry["pred"],"fresh prediction")
    for tag,diff in zip(("iid","smooth"),np.split(np.abs(pred-y),2)):
        same([int((diff==0).sum()),int(diff.sum())],entry[tag],"grade")


def audit(call):
    acquisition={b:Counter() for b in BUYERS}
    totals={f"{k}/{cap}":Counter() for k in ("changed","control") for cap in ("16","32")}
    raw={m:Counter() for m in ("start","library","random","local","pooled","exact","soft")}
    memo={}
    gap=0.
    grades=0
    for r in records():
        h,k=r["group"],r["kind"]
        ref,flip=source(h,k)
        same((ref,flip),(r["ref"],r["head"]),"source")
        same(sorted(r["paths"]),sorted(BUYERS),"buyer coverage")
        for b,d in r["paths"].items():
            ledger=transcript(d,h,k,b,ref,flip,call,acquisition[b])
            for arm in (d,d["soft"],d["exact"]):
                same((arm["group"],arm["kind"],arm["buyer"]),(h,k,b),"identity")
                same(sorted(arm["fits"]),["16","32"],"caps")
                require(arm["seal"]==sha(arm["fits"]["16"]),"frozen receipt")
            deploy={"reference":ref}
            for cap in ("16","32"):
                label=("changed" if k in KINDS[:2] else "control")+"/"+cap
                selected,err=winners(d,cap,ledger[:int(cap)],ref,call,memo,totals[label],raw)
                gap=max(gap,err)
                if cap=="32":
                    same({name:d["scores"][cap][name] for name in deploy},d["scores"]["16"],"frozen")
                deploy.update({name+("" if cap=="16" else cap):g for name,g in selected.items()})
                same(sorted(deploy),sorted(d["scores"][cap]),"arms")
            words=goals(h)
            targets=np.array([reading(ref,q) for q in words])
            if flip:
                targets=64-targets
            require(sha(list(zip(words,targets.tolist())))==r["goals"],"targets")
            for name,g in deploy.items():
                grade(g,ref,words,flip,targets,d["scores"]["32"][name])
                grades+=1
    return dict(groups=8,units=32,paths=96,paid=96*32,symbols=96*32*32,
                endpoints=len(memo),graded=grades,acquisition=acquisition,structural=totals,
                max_agreement_error=gap,raw=raw)


if __name__=="__main__":
    print(canonical(audit(shared_sampler())).decode())
