"""Bounded material inversion from normalized count transcripts only."""
from collections import Counter, defaultdict
import ctypes as C
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
import json
import os
from pathlib import Path
import re
from subprocess import run
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
CAP = 48
NODE_LIMIT = 12_000_000
REVERSE_LIMIT = 6_000_000
RESOURCE = 2_500_000
TRIALS = 192**48


def require(x,message):
    if not x:
        raise ValueError(message)


def check(rows):
    require(type(rows) in (tuple,list) and 1<=len(rows)<=32,"observations")
    for word,y in rows:
        require(type(word) in (tuple,list) and len(word)==32 and
                all(type(x) is int and 0<=x<=192 for x in word),"word")
        require(type(y) is int and 0<=y<=32,"normalized response")


@lru_cache(1)
def prepare():
    src = ROOT/"exact.cpp"
    cache = ROOT/".cache"
    cache.mkdir(exist_ok=True)
    target = cache/("exact-"+sha256(src.read_bytes()).hexdigest()+".so")
    if not target.exists():
        with TemporaryDirectory(dir=cache) as temp:
            built = Path(temp)/"solver.so"
            run(["g++","-O3","-std=c++17","-march=native","-fPIC","-shared",src,"-o",built],
                env=dict(os.environ,TMPDIR=temp),check=True)
            os.replace(built,target)
    fn = C.CDLL(str(target)).bands
    ptr = C.POINTER(C.c_int)
    fn.argtypes = [ptr,C.c_int,C.c_int,C.c_int,C.c_int,ptr,ptr]
    fn.restype = C.c_int
    return fn


def masks(program):
    left,right,mode = program
    require(all(len(x)==16 and all(0<=v<12 for v in x) and
                all(abs(a-b)<=1 for a,b in zip(x,x[1:])) for x in (left,right)),"walk")
    return tuple((((7<<a)|(7<<b))>>1)&4095 for a,b in zip(left,right))


def reply(material,mode,word):
    bits = sum(((material[x//12]>>(x%12))&1)<<k for k,x in enumerate(word) if x!=192)
    return (bits&~(bits<<1) if mode else bits).bit_count()


PAIRS = defaultdict(list)
for a,b in product(range(12),repeat=2):
    PAIRS[(((7<<a)|(7<<b))>>1)&4095].append((a,b))


def witness(material,mode):
    """Count labeled, clipped proposal paths behind one observable mask sequence."""
    front = {(a,b):(1,([a],[b])) for a,b in PAIRS[material[0]]}
    for mask in material[1:]:
        following = {}
        for u,v in PAIRS[mask]:
            count = 0
            best = None
            for (a,b),(weight,(left,right)) in front.items():
                if max(abs(u-a),abs(v-b))>1:
                    continue
                # A stationary edge move has two distinct clipped proposals.
                count += weight << (int(u==a and a in (0,11))+int(v==b and b in (0,11)))
                candidate = left+[u],right+[v]
                if best is None or candidate<best:
                    best = candidate
            if count:
                following[u,v] = count,best
        front = following
    require(front,"nonphysical witness")
    left,right = min(v[1] for v in front.values())
    return [left,right,mode],sum(v[0] for v in front.values())


def native(rows,mode,budget,cap,reverse=False):
    def xform(token):
        return token if token==192 or not reverse else (15-token//12)*12+token%12
    data = (C.c_int*(33*len(rows)))(*(v for q,y in rows for v in [*map(xform,q),y]))
    out = (C.c_int*(16*cap))()
    log = (C.c_int*7)()
    n = prepare()(data,len(rows),mode,budget,cap,out,log)
    require(n>=0,"native invocation")
    bank = [tuple(out[16*i:16*i+16]) for i in range(n)]
    if reverse:
        bank = [m[::-1] for m in bank]
    require(len(set(bank))==n,"duplicate materials")
    trials,accepted,groups,stopped,cells,linear,nonlinear = log
    return set(bank),dict(reverse=reverse,trials=trials,accepted=accepted,groups=groups,words64=cells,
        linear=linear,nonlinear=nonlinear,count=n,stop=("support" if n==cap else "trials") if stopped else "")


@lru_cache(1)
def z3_api():
    so = C.CDLL("libz3.so.4")
    def f(name,out,*args):
        fn = getattr(so,"Z3_"+name)
        fn.argtypes = args
        fn.restype = out
        return fn
    p,t = C.c_void_p,C.c_char_p
    return (f("mk_config",p),f("mk_context",p,p),f("del_config",None,p),f("del_context",None,p),
            f("eval_smtlib2_string",t,p,t),f("get_full_version",t))


def formula(rows,mode):
    # A threshold literal b[k,x,j] means center k at x is at most j.
    s = ["(set-logic QF_FD)","(set-option :produce-models true)"]
    def var(n):
        s.append(f"(declare-const {n} Bool)")
    def claim(e):
        s.append(f"(assert {e})")
    def name(k,x,j):
        return "true" if j>=11 else "false" if j<0 else f"b{k}_{x}_{j}"
    def neg(e):
        return "true" if e=="false" else "false" if e=="true" else f"(not {e})"
    def hit(k,x,j):
        return f"(and {name(k,x,j+1)} {neg(name(k,x,j-2))})"
    for x in range(16):
        for k in range(2):
            for j in range(11):
                v = name(k,x,j)
                var(v)
                if j:
                    claim(f"(=> {name(k,x,j-1)} {v})")
                if k:
                    claim(f"(=> {v} {name(0,x,j)})")
                if x and j:
                    claim(f"(=> {name(k,x-1,j-1)} {v})")
                    claim(f"(=> {name(k,x,j-1)} {name(k,x-1,j)})")
        for j in range(12):
            v = f"h{12*x+j}"
            var(v)
            claim(f"(= {v} (or {hit(0,x,j)} {hit(1,x,j)}))")
    for word,y in rows:
        counts = Counter()
        last = 192
        for q in word:
            if q!=192:
                if not mode or last==192:
                    counts[f"h{q}"] += 1
                elif last!=q:
                    counts[f"(and h{q} (not h{last}))"] += 1
            last = q
        if y>sum(counts.values()):
            claim("false")
        elif y:
            claim(f"((_ pbeq {y} {' '.join(map(str,counts.values()))}) {' '.join(counts)})")
        elif counts:
            claim("(and "+" ".join(map(neg,counts))+")")
    return "\n".join(s)


def boolean(rows,mode,limit):
    try:
        make,init,dcfg,dctx,evaluate,version = z3_api()
    except OSError:
        return None,dict(status="unavailable",units=0)
    cfg = make()
    ctx = init(cfg)
    dcfg(cfg)
    def send(expr):
        return evaluate(ctx,expr.encode()).decode().strip()
    try:
        status = send(f"(set-option :rlimit {limit})\n"+formula(rows,mode)+"\n(check-sat)")
        require(status in ("unsat","sat","unknown"),"solver response")
        stat = send("(get-info :all-statistics)")
        units = int(re.search(r":rlimit-count\s+([0-9]+)",stat).group(1))
        material = None
        if status=="sat":
            result = send("(get-value ("+" ".join(f"h{i}" for i in range(192))+"))")
            vals = {int(i):int(bit=="true") for i,bit in re.findall(r"\(h(\d+) (true|false)\)",result)}
            require(len(vals)==192,"solver witness")
            material = tuple(sum(vals[12*x+y]<<y for y in range(12)) for x in range(16))
        return material,dict(status=status,units=units,version=version().decode())
    finally:
        dctx(ctx)


@lru_cache(maxsize=8192)
def exact_hits(a,b,common,ma,mb):
    # Integer polynomial coefficients packed in non-overlapping fields.
    # Each symbol adds 1 + the difference of the two count increments.
    weights = (192-a-b+common,a-common,b-common,common)
    k = TRIALS.bit_length()
    step = [[k*(1+int(bool(dst&1) and not (ma and src&1))-
                   int(bool(dst&2) and not (mb and src&2))) for src in range(4)] for dst in range(4)]
    poly = [1,0,0,0]
    for _ in range(48):
        poly = [weight*sum(p<<r for p,r in zip(poly,row)) if weight else 0 for weight,row in zip(weights,step)]
    return (sum(poly)>>(48*k))&((1<<k)-1)


def select(keys,weights):
    masks192 = [sum(v<<(12*i) for i,v in enumerate(material)) for mode,material in keys]
    values = [TRIALS*w for w in weights]
    for i,j in combinations(range(len(keys)),2):
        a,b = masks192[i],masks192[j]
        count = exact_hits(a.bit_count(),b.bit_count(),(a&b).bit_count(),keys[i][0],keys[j][0])
        values[i] += weights[j]*count
        values[j] += weights[i]*count
    pos = max(range(len(keys)),key=lambda j:(values[j],weights[j]),default=None)
    return pos,None if pos is None else values[pos]/(TRIALS*sum(weights))


def solve(rows,*,trials=NODE_LIMIT,reverse=REVERSE_LIMIT,cap=CAP,units=RESOURCE):
    check(rows)
    require(all(type(v) is int for v in (trials,reverse,cap,units)) and
            1<=trials<=100_000_000 and 0<=reverse<=100_000_000 and
            1<=cap<=1024 and 0<=units<=100_000_000,"resource settings")
    keys,logs = [],[]
    for mode in (0,1):
        seen,first = native(rows,mode,trials,cap)
        calls = [first]
        full = not first["stop"]
        if not full and reverse and not seen:
            more,record = native(rows,mode,reverse,cap,True)
            calls.append(record)
            seen |= more
            full = not record["stop"]
        sat = dict(status="unused",units=0)
        if not full and units and not seen:
            candidate,sat = boolean(rows,mode,units)
            if candidate:
                seen.add(candidate)
            full = sat["status"]=="unsat"
        logs.append(dict(mode=mode,complete=full,count=len(seen),native=calls,sat=sat))
        keys.extend((mode,material) for material in sorted(seen))
    bank,weights = [],[]
    for mode,material in keys:
        graph,weight = witness(material,mode)
        require(masks(graph)==material and all(reply(material,mode,q)==y for q,y in rows),"invalid witness")
        bank.append(graph)
        weights.append(weight)
    selected,agreement = select(keys,weights)
    stats = dict(complete=all(log["complete"] for log in logs),count=len(bank),by_mode=[z["count"] for z in logs],
       modes=logs,selected=selected,witnesses=bank,weights=weights,agreement=agreement,
       digest=sha256(json.dumps(bank,separators=(",",":")).encode()).hexdigest(),
       trials=sum(c["trials"] for z in logs for c in z["native"]),
       accepted=sum(c["accepted"] for z in logs for c in z["native"]),
       z3_units=sum(z["sat"]["units"] for z in logs),
       parameters=dict(trials=trials,reverse=reverse,cap=cap,units=units))
    return (None if selected is None else bank[selected]),stats
