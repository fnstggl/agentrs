"""Independent opening inverse, structural rank and buyer replay. No goal data used."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
import base64
import json
import lzma
import os
import subprocess
import sys
import tempfile

for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
from lanes import equivalence as eq

OLD = [[[i,i+1,0] for i in range(0,8,2)]]
OLD_KEY = eq.signature(OLD)
KINDS = ("direct","memory","keep","recode")
BUYERS = ("repeat","passive","paired","active")
ZERO = [0]*8


def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def sha(x):
    return sha256(x if isinstance(x,bytes) else canonical(x)).hexdigest()


def require(v,msg):
    if not v:
        raise ValueError(msg)


def same(x,y,msg):
    require(canonical(x)==canonical(y),msg)


def laws(h):
    rng = Random(1731081+h)
    g = []
    for _ in range(4):
        v = list(range(8))
        rng.shuffle(v)
        g.append(sorted([[x,y,0] for x,y in zip(v[::2],v[1::2])],key=lambda t:min(t[:2])))
    mixed = [[e[:] for e in stage] for stage in g]
    for j in rng.sample(range(4),2):
        mixed[-1][j][2] = 1
    return dict(direct=(g,0),memory=(mixed,0),keep=(OLD,0),recode=(OLD,1))


def streams(h):
    def seq(key,n,tied=False):
        rng = Random(f"routing/line/{h}/{key}")
        return [[([rng.randrange(8) for _ in range(8)] if tied else rng.sample(range(8),8))
                 for _ in range(2)] for _ in range(n)]
    opening = [[ZERO,ZERO]]+[[x,x] for x,y in seq("start",7)]
    offers = [seq(f"ordered/{t}",32)+seq(f"ties/{t}",32,True) for t in range(8)]
    repeat = [[x,x] for x,y in seq("repeat",8)]
    paired = [[ZERO,x] for x,y in opening[1:]]+[offers[-1][0]]
    return opening,offers,repeat,paired,seq("later",16)


@lru_cache(maxsize=1680)
def stage(code):
    pair = [(i,k) for i in range(8) if (k:=(code>>(4*i))&15)<8]
    require(len(pair)==4 and all((code>>(4*j)&15)==i+8 for i,j in pair),"stage coding")
    return sorted(pair,key=min)


def decode(raw):
    return [[[i,j,int(t==3 and bool(raw[-1]&(1<<i)))] for i,j in stage(v)] for t,v in enumerate(raw[:4])]


def expand(data):
    prefixes = [tuple(map(int,row.split())) for row in data.splitlines()]
    require(len(prefixes)==len(set(prefixes)) and len(prefixes)>0,"reverse enumeration")
    groups = {}
    for words in prefixes:
        x = list(eq.INPUTS)
        for s in words[:3]:
            for i,j in stage(s):
                x[i],x[j] = x[i]&x[j],x[i]|x[j]
        final = stage(words[3])
        for delays in [(),*combinations(range(4),2)]:
            bitmask = sum((1<<i)|(1<<j) for j0,(i,j) in enumerate(final) if j0 in delays)
            choices = [None]*8
            for t,(i,j) in enumerate(final):
                u,v = x[i],x[j]
                q = (u&~v) if t in delays else 0
                if q:
                    choices[i],choices[j] = (u,v,q),(v,u,q)
                else:
                    choices[i],choices[j] = (u&v,u&v,0),(u|v,u|v,0)
            key = (0,tuple(choices))
            code = words+(bitmask,)
            entry = groups.setdefault(key,[code,0,0])
            entry[0] = min(entry[0],code)
            entry[1+int(bool(delays))] += 1
    bank = {}
    for key,(code,d,h) in sorted(groups.items(),key=lambda x:x[1][0]):
        graph = decode(code)
        require(eq.signature(graph)==key,"independent coding")
        bank[key] = graph,d,h
    return bank


def check_bank(bank,stats):
    graphs,d,h = zip(*bank.values())
    keys = [tuple((a,b if q else 0,q) for a,b,q in key[1]) for key in bank]
    expected = dict(complete=True,stop="",direct=sum(d),delayed=sum(h),completions=sum(d)+sum(h),
                    classes=len(bank),digest=sha(graphs),class_digest=sha(keys),
                    direct_by_class=d,delayed_by_class=h,weights=[6*x+y for x,y in zip(d,h)])
    for k,v in expected.items():
        same(stats[k],v,"support "+k)


def predict(keys,queries):
    # Evaluate threshold truth tables, preserving repeated integer cuts.
    pack = b"".join(x.to_bytes(32,"little") for _,key in keys for row in key for x in row)
    tab = np.unpackbits(np.frombuffer(pack,np.uint8),bitorder="little").reshape(len(keys),8,3,256)
    x = np.asarray(queries,dtype=np.int16)
    ans = np.zeros((3,len(keys),8,len(queries)),np.uint8)
    for t in range(1,8):
        prior,now = ((x>=t)@(1<<np.arange(8))).T
        ans[0] += tab[:,:,0,now]
        ans[1] += tab[:,:,1,now]
        ans[2] |= tab[:,:,2,prior]
    return np.where(ans[2],ans[1],ans[0]).transpose(0,2,1)


def shrink(bank,rows):
    y = predict(list(bank),[x[:2] for x in rows])
    ok = (y==[r[2] for r in rows]).all((1,2))
    return {k:bank[k] for k,keep in zip(bank,ok) if keep}


def sampled(keys,weights,n):
    rng = Random(54107832)
    requests = [[rng.sample(range(8),8),rng.sample(range(8),8)] for _ in range(n)]
    totals = [0]*len(keys)
    for start in range(0,n,256):
        out = predict(keys,requests[start:start+256])
        for block in out.transpose(1,0,2):
            counts = Counter()
            labels = block.copy().view("<u8").ravel().tolist()
            for value,count in zip(labels,weights):
                counts[value] += count
            for j,key in enumerate(labels):
                totals[j] += counts[key]
    return totals


def rank(bank,record,sums):
    keys = list(bank)
    items = list(bank.values())
    w = [6*d+h for graph,d,h in items]
    n = len(keys)
    exact = n<=64
    size = 1 if n==1 else 40320**2 if exact else max(1,min(8192,2**20//n))
    scale = sum(w)*size
    exact_size = 40320**2 if n>1 else 1
    actual = [sum(w)*exact_size]*n
    for i,j in combinations(range(n),2):
        cost,_ = eq.risk(keys[i],keys[j])
        actual[i] -= cost*w[j]
        actual[j] -= cost*w[i]
    if exact:
        score,count = actual,len(set(map(eq.permutation_key,keys)))
    else:
        score,count = sampled(keys,w,size),None
    chosen = max(range(n),key=lambda j:(score[j],w[j]))
    if not exact:
        optimal = max(range(n),key=lambda j:(actual[j],w[j]))
        sums["sampled_also_exact"] += int(chosen==optimal)
    expected = dict(ranking_exact=exact,scores=score,design=size,primary_classes=count,
                    scale=scale,chosen=chosen,ties=score.count(score[chosen]),agreement=score[chosen]/scale)
    for k,v in expected.items():
        same(record[k],v,"rank "+k)
    return items[chosen][0]


def maximize(keys,w):
    # Independently maximize the weighted pairwise L1 distance. Work by
    # XORing each candidate pair, instead of accumulating per-lane masses.
    seen = set()
    peak = -1
    for mask in range(256):
        modes = tuple(tuple(b if (q>>mask)&1 else a for a,b,q in key[1]) for key in keys)
        if modes in seen:
            continue
        seen.add(modes)
        gain = [0]*256
        for i,j in combinations(range(len(keys)),2):
            product = w[i]*w[j]
            for a,b in zip(modes[i],modes[j]):
                bits = a^b
                while bits:
                    low = bits&-bits
                    gain[low.bit_length()-1] += product
                    bits ^= low
        # Retain the lexicographically first lane-removal sequence on ties.
        dynamic = [(0,())]
        for u in range(1,256):
            score,lane = max((dynamic[u^(1<<lane)][0],-lane) for lane in range(8) if u>>lane&1)
            lane = -lane
            dynamic.append((score+gain[u],(lane,)+dynamic[u^(1<<lane)][1]))
        val,order = dynamic[-1]
        if val>peak:
            peak = val
            best = [[(mask>>i)&1 for i in range(8)],[order.index(i) for i in range(8)]]
    return best,peak


def intervene(bank,viable,offered):
    distribution = {key:[g,6*d+h] for key,(g,d,h) in bank.items()}
    if viable:
        distribution.setdefault(OLD_KEY,[OLD,0])[1] += 6*1680**4
    keys = sorted(distribution,key=lambda k:-distribution[k][1])
    graphs,w = zip(*(distribution[k] for k in keys))
    menu = list(offered)
    distance = 0
    if len(keys)>1:
        for a,b in combinations(keys[:8],2):
            p,x = eq.separate(a,b,rich=True)
            require(eq.response(a,p,x)!=eq.response(b,p,x),"separating offer")
            menu.append([p,x])
        extra,distance = maximize(keys[:8],w[:8])
        menu.append(extra)
    forecasts = predict(keys,menu)
    gains = []
    for answers in forecasts.transpose(1,0,2):
        # Accumulate cross-bucket mass directly by adding each new model.
        mass = Counter()
        total = 0
        gain = 0
        for col,v in zip(answers,w):
            key = bytes(col)
            gain += 2*(total-mass[key])*v
            total += v
            mass[key] += v
        gains.append(gain)
    pick = gains.index(max(gains))
    record = dict(bank=sha(graphs),weights=sha(w),classes=len(w),mass=sum(w),options=sha(menu),
                  forecast=sha(forecasts.tobytes()),count=len(menu)*len(keys),gains=gains,
                  absolute=distance,pick=pick)
    return menu[pick],record


def path(h,k,b,d,initial,sums):
    same([d["group"],d["kind"],d["buyer"]],[h,k,b],"identity")
    graph,flip = laws(h)[k]
    target = eq.signature(graph,flip)
    opening,options,repeat,paired,later = streams(h)
    def ask(q):
        return [*q,eq.response(target,*q)]
    def normalized(rows):
        return [[a,x,[(7-z if flip else z) for z in y]] for a,x,y in rows]
    paid = [ask(q) for q in opening]
    require(flip==(paid[0][-1]==[7]*8),"head")
    record = d["session"]
    active = b=="active"
    bank = initial if active and not flip else {}
    if bank:
        check_bank(bank,record["initial"])
    else:
        same(record["initial"],None,"inactive bank")
    keep = all(eq.response(OLD_KEY,a,x)==y for a,x,y in normalized(paid))
    require(len(record["log"])==8,"log length")
    for i,step in enumerate(record["log"]):
        if active:
            q,info = intervene(bank,keep,[*options[i],paired[i]])
            sums["adaptive_predictions"] += info["count"]
        else:
            q = {"repeat":repeat[i],"passive":options[i][0],"paired":paired[i]}[b]
            info = dict(forecast=eq.response(OLD_KEY,*q),count=1)
        raw = dict(prefix=sha(paid),query=q,decision=info)
        paid.append(ask(q))
        row = normalized(paid[-1:])
        if bank:
            bank = shrink(bank,row)
        keep &= row[0][-1]==eq.response(OLD_KEY,*q)
        same(step,dict(raw,seal=sha(raw),after=len(bank),unchanged=keep),"acquisition")
    paid += [ask(q) for q in later]
    same(paid,d["paid"],"paid")
    same(d["lock"],sha(d["cap"]["16"]),"freeze")
    bank = initial
    for cap in ("16","32"):
        n = int(cap)
        obs = normalized(paid[:n])
        if n==16:
            bank = shrink(bank,obs)
        else:
            bank = shrink(bank,obs[16:])
        require(eq.signature(graph) in bank,"true class")
        saved = d["cap"][cap]
        check_bank(bank,saved["structural"])
        keep = OLD_KEY in bank
        same([saved["keep"],saved["head"],saved["paid"]],[keep,flip,sha(paid[:n])],"prefix")
        elected = rank(bank,saved["rank"],sums)
        same(elected,saved["raw"]["structural"],"selected representative")
        same(elected,saved["graphs"]["unprotected"],"unprotected representative")
        for key,proposal in saved["raw"].items():
            same(saved["graphs"][key],OLD if keep else proposal,"safeguard")
        sums["exact_rank" if len(bank)<=64 else "sampled_rank"] += 1
        sums["fresh"] += 1
        if n==32:
            chronological = d["revision"]
            graphs = [g for g,a,c in bank.values()]
            weights = [6*a+c for g,a,c in bank.values()]
            expected = dict(set=sha(graphs),weights=sha(weights),size=len(bank),selected=elected,rank=saved["rank"])
            same({k:chronological[k] for k in expected},expected,"reconditioning")
    sums["paths"] += 1
    sums["purchases"] += len(paid)


def read(root,h,local):
    if local:
        return {k:{b:json.loads((root/".cache"/f"probe-{h}-{k}-{b}.json").read_bytes()) for b in BUYERS}
                for k in KINDS}
    src = (root/f"pilot-{h}.xz.b64").read_bytes().strip()
    data = [json.loads(m) for m in lzma.decompress(base64.b64decode(src,validate=True)).splitlines()]
    same([(r["group"],r["kind"]) for r in data],[(h,k) for k in KINDS],"coverage")
    return {r["kind"]:r["paths"] for r in data}


def reverse(binary,opening):
    require(all(a==b and sorted(a)==sorted(y)==list(range(8)) for a,b,y in opening),"repeated permutations")
    observations = "\n".join(" ".join(map(str,a+y)) for a,b,y in opening)
    return subprocess.check_output([binary],input=observations.encode())


def audit(root,binary,local=False,cache=None):
    sums,counts = Counter(),{}
    for h in range(8):
        records = read(root,h,local)
        for cls,other in (("direct","memory"),("keep","recode")):
            opening = records[cls]["active"]["paid"][1:8]
            raw = reverse(binary,opening) if cache is None else (cache/f"sets-{h}-{cls}").read_bytes()
            support = expand(raw)
            counts[f"{h}/{cls}"] = [len(raw.splitlines()),len(support)]
            for k in (cls,other):
                require(set(records[k])==set(BUYERS),"buyer coverage")
                for b in BUYERS:
                    path(h,k,b,records[k][b],support,sums)
    return dict(totals=sums,opening_direct_and_classes=counts)


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp)/"reverse"
        subprocess.run(["g++","-O2","-std=c++17",Path(__file__).with_name("reverse.cpp"),"-o",exe],check=True,
                       env=dict(os.environ,TMPDIR=tmp))
        print(canonical(audit(Path("lanes"),exe,"--local" in sys.argv)).decode())
