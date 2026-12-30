"""Independent pilot reader. Run from evidence with Python and NumPy, see review.md."""
import base64
import ctypes
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
import json
import lzma
from math import comb
import os
from pathlib import Path
from random import Random
import subprocess
import sys
import tempfile

for var in ("OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

P = list(combinations(range(8), 2))
L = [(a, b, 0) for a, b in P] + [(a, b, 1) for i, j in P for a, b in ((i,j),(j,i))]
E = [(*link,s) for link in L for s in (-1,1)]
LABEL = np.array([P.index(tuple(sorted(e[:2]))) for e in E])
SIX = comb(28,6) * 2**6
RATIO = comb(6,3) * 2**3
BUYERS = ("passive","fixed","design","active")
KINDS = ("same","handoff","keep","recode")
CONTROL = ("library","logit","beam","random")
NAMES = ("start",*CONTROL,"inverse","changed")


def canonical(v):
    return json.dumps(v, sort_keys=True, separators=(",",":"), allow_nan=False).encode()


def sha(v):
    return sha256(v if isinstance(v,bytes) else canonical(v)).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def same(a,b,reason):
    require(canonical(a) == canonical(b),reason)


def close(a,b,reason):
    x,y = np.asarray(a),np.asarray(b)
    require(x.shape == y.shape and np.allclose(x,y,rtol=1e-12,atol=1e-12),reason)


def laws(h):
    rng = Random(917502+h)
    indices = rng.sample(range(28),6)
    s = [2*rng.randrange(2)-1 for _ in indices]
    g = [[*P[q],0,r] for q,r in zip(indices,s)]
    d = [r[:] for r in g]
    for q in sorted(rng.sample(range(6),3)):
        a,b = d[q][:2]
        d[q][:3] = [b,a,1] if rng.getrandbits(1) else [a,b,1]
    return {"same":(g,0),"handoff":(d,0),"keep":([],0),"recode":([],1)}


def stream(h,key,n,t=5,equal=False):
    rng = Random(f"AB/schedules/{h}/{key}")
    for _ in range(n):
        a = [rng.randrange(256) for j in range(t)]
        if equal:
            x = [v >> j & 1 for v in a for j in range(8)]
            rng.shuffle(x)
            b = [int("".join(map(str,x[i:i+8][::-1])),2) for i in range(0,len(x),8)]
        else:
            b = [rng.randrange(256) for j in range(t)]
        yield [a,b]


def public(h):
    rest = next(stream(h,"start",1))[0]
    initial = [[rest,rest],*stream(h,"shared",7,equal=True)]
    fixed,opts = [],[]
    for k in range(8):
        a = [sum(1<<((k+v)%8) for v in range(i,i+3)) for i in range(0,10,2)]
        fixed.append([a,[a[1],a[3],a[0],a[4],a[2]]])
        opts.append([*stream(h,f"options/{k}",32),*stream(h,f"balanced/{k}",32,equal=True)])
    return initial,fixed,opts,list(stream(h,"rebuild",16))


def isolated():
    for i,j,d in L:
        u,v = 1<<i,1<<j
        a,b = [u,0,0,0,0],[u,0,v,0,0]
        a[d] += v
        yield [a,b]
        yield [b,a]


def effect(g,x):
    # Bit t of each column represents activation at shift t.
    columns = [sum((v>>k&1)<<t for t,v in enumerate(x)) for k in range(8)]
    return sum(map(int.bit_count,x))+sum(s*((columns[i]<<d)&columns[j]).bit_count() for i,j,d,s in g)


def answer(g,f,a,b):
    return int(effect(g,a)>=effect(g,b)) ^ f


def features(pairs):
    # Compute both sides at once. Adjacent shifts never cross boundaries.
    t = np.asarray(pairs,dtype=np.int16)
    bits = (t[...,None] >> np.arange(8,dtype=np.int16)) & 1
    n = bits.sum((2,3))
    x = np.empty((len(t),84),np.int16)
    for d,k in ((0,slice(28)),(1,slice(28,None))):
        earlier,later = bits[:,:,:t.shape[2]-d],bits[:,:,d:]
        cov = np.einsum("nsti,nstj->nsij",earlier,later)
        a,b,_ = np.asarray(L[k]).T
        x[:,k] = (cov[:,0]-cov[:,1])[:,a,b]
    return n[:,0]-n[:,1],x


def blind(initial,menus):
    precision = np.eye(84)
    for i,qs in enumerate([[p] for p in initial]+menus):
        m,x = features(qs)
        a = x/np.sqrt(1+(m+.5)**2)[:,None]
        gain = (a*np.linalg.solve(precision,a.T).T).sum(1)
        if i >= len(initial):
            selected = yield gain
        else:
            selected = 0
        precision += np.outer(a[selected],a[selected])


def compile_bytes(g):
    require(len(g)<=6 and all(tuple(e) in E for e in g),"illegal syntax")
    require(len({frozenset(e[:2]) for e in g})==len(g),"duplicate site")
    cells,nodes,seen = [0],[],{}
    def node(op,*args):
        key = (op,*args)
        if op=="write" or key not in seen:
            seen[key] = len(nodes)
            nodes.append(key)
        return seen[key]
    inp = node("input")
    def gain(i,j=None,s=1):
        if j is None:
            table = tuple(q.bit_count() for q in range(256))
        else:
            table = tuple(s*(q>>i & q>>j & 1) for q in range(256))
        return node("gather",inp,table+tuple(-v for v in table)+(0,))
    acc = node("combine",node("read",0),gain(None))
    for i,j,d,s in g:
        if d:
            if len(cells)==1:
                cells.append(512)
                history = node("read",1)
                node("write",1,inp)
            hit = node("gather",history,tuple(q>>i&1 for q in range(513)))
            value = gain(j,j,s)
            delta = node("select",node("compare",hit,node("constant",1)),value,node("constant",0))
        else:
            delta = gain(i,j,s)
        acc = node("combine",acc,delta)
    node("write",0,acc)
    result = node("gather",node("affine",acc,1,280),(0,)*280+(1,)*281)
    require(len(nodes)<=256 and len(nodes)+sum(len(q[2]) for q in nodes if q[0]=="gather")<=65536,"D01 size")
    return canonical(dict(nodes=nodes,initial=cells,out=result))


def run(raw,words):
    vm = json.loads(raw)
    nodes = vm["nodes"]
    tables = {j:np.array(q[2],np.int32) for j,q in enumerate(nodes) if q[0]=="gather"}
    memory = vm["initial"]
    for inputs in np.asarray(words,np.int32).T:
        writes,values = memory[:],[]
        for j,(op,*a) in enumerate(nodes):
            if op=="input":
                y = inputs
            elif op=="constant":
                y = a[0]
            elif op=="read":
                y = memory[a[0]]
            elif op=="write":
                writes[a[0]] = values[a[1]]
                y = None
            elif op=="compare":
                y = values[a[0]]==values[a[1]]
            elif op=="select":
                y = np.where(values[a[0]],values[a[1]],values[a[2]])
            elif op=="gather":
                k = values[a[0]]
                require(np.min(k)>=0 and np.max(k)<len(tables[j]),"out of bounds")
                y = tables[j][k]
            elif op=="combine":
                y = values[a[0]]+values[a[1]]
            elif op=="affine":
                y = values[a[0]]*a[1]+a[2]
            else:
                raise ValueError("unexpected D01 instruction")
            values.append(y)
        memory = writes
    return values[vm["out"]]


def encode(a,b):
    return [*a,512,*(v+256 for v in b),512]


def grade(g,head,tests,words,targets,cache):
    key = tuple(map(tuple,g))
    if key not in cache:
        raw = compile_bytes(g)
        vm = json.loads(raw)
        bits = run(raw,words)
        require(np.array_equal(bits,[answer(g,0,a,b) for a,b in tests]),"program semantics")
        cache[key] = dict(hash=sha(raw),nodes=len(vm["nodes"]),cells=len(vm["initial"]),bytes=len(raw)),bits
    meta,bits = cache[key]
    pred = (bits^head).astype(np.uint8)
    a,b = (pred==targets).reshape(2,-1).sum(1)
    return dict(meta,head=head,pred=sha(pred.tobytes()),iid=int(a),equal=int(b))


def records(root):
    checks,rows = [],[]
    for h in range(8):
        p = root / f"pilot-{h}.xz.b64"
        content = p.read_bytes()
        checks.append(f"{sha(content)}  matchup/{p.name}\n")
        raw = lzma.decompress(base64.b64decode(content.strip(),validate=True))
        group = [json.loads(v) for v in raw.splitlines()]
        same([(r["group"],r["kind"]) for r in group],[(h,k) for k in KINDS],"case coverage")
        require(raw==b"".join(canonical(v)+b"\n" for v in group),"canonical archive")
        rows.extend(group)
    require("".join(checks)==(root / "pilot.sha256").read_text(),"archive hashes")
    return rows


def native(root):
    # Only shared implementation. Build locally from reviewed bytes, never load a cached binary.
    source = (root/"duo_inverse.cpp").read_bytes()
    require(sha(source)=="1573373e2b2cc5326014354088bb2cf2134735374981dd8cab11484fb96ca23e","native source")
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp)/"support.so"
        subprocess.run(["g++","-std=c++17","-march=native","-O3","-shared","-fPIC","-x","c++","-","-o",binary],
                       input=source, check=True, env=dict(os.environ,TMPDIR=tmp))
        fn = ctypes.CDLL(str(binary)).duo_inverse
        num = ctypes.c_int
        ptr = ctypes.POINTER(num)
        fn.argtypes = [num,ptr,num,num,ctypes.c_uint64,ptr]
        fn.restype = ctypes.c_char_p
    def call(rows):
        n = len(rows)
        require(8<=n<=16 or n==32,"purchase count")
        buyer = n<16
        sample = 1024 if buyer else 4096
        flat = []
        for a,b,v in rows:
            require(len(a)==len(b)==5 and v in (0,1) and
                    all(type(t) is int and 0<=t<256 for t in a+b),"bad row")
            flat.extend(a+b+[v])
        out = (num*(12*sample))()
        # design=1 gives the identical sample without using the medoid search.
        report = json.loads(fn(n,(num*len(flat))(*flat),sample,0 if buyer else 1,
                               761124+n-8 if buyer else 72264591,out))
        count = report["sample_direct"]+report["sample_delayed"]
        return report,np.ctypeslib.as_array(out).reshape(-1,6)[:count].copy()
    return call


# Native codes group by unordered pair, unlike public design feature order.
DECODE = [(*link,s) for i,j in P for link in ((i,j,0),(i,j,1),(j,i,1)) for s in (-1,1)]
COLUMN = np.array([L.index(e[:3]) for e in DECODE])
SIGN = np.array([e[3] for e in DECODE],np.int16)


def predictions(bank,design):
    nominal,x = design
    y = np.broadcast_to(nominal.astype(np.int16),(len(bank),len(x))).copy()
    terms = (x[:,COLUMN]*SIGN).T
    for col in bank.T:
        y += terms[col]
    return y>=0


@lru_cache(None)
def extra():
    # Low bytes of the 64-bit MT sequence that defines the separate medoid study.
    mask = 2**64-1
    def generator():
        state = [1729061]
        for j in range(1,312):
            last = state[-1]
            state.append((6364136223846793005*(last^(last>>62))+j)&mask)
        while True:
            for i in range(312):
                x = (state[i]&0xffffffff80000000) | (state[(i+1)%312]&0x7fffffff)
                q = state[(i+156)%312]^(x>>1)^((x&1)*0xb5026f5aa96619e9)
                state[i] = q
                q ^= (q>>29)&0x5555555555555555
                q ^= (q<<17)&0x71d67fffeda60000
                q ^= (q<<37)&0xfff7eee000000000
                yield (q^(q>>43))&255
    rng = generator()
    return features([[[next(rng) for _ in range(10)] for _ in range(2)] for _ in range(512)])


def medoid(bank,a,direct,delayed):
    if len(bank)<2:
        return dict(ties=len(bank),recommended=0,agreement=float(len(bank)),
                    vote_agreement=float(len(bank)),design_preds=0)
    b = len(bank)-a
    Y = predictions(bank,extra()).astype(float)
    # Decompose the weighted objective into separate exact family hit counts.
    w = [RATIO*direct*max(1,b),delayed*max(1,a)]
    norm = a*w[0]+b*w[1]
    positive = [0]*512
    agree = [0]*len(bank)
    for part,weight in zip((Y[:a],Y[a:]),w):
        nz = part.sum(0)
        counts = Y@(2*nz-len(part)) + (len(part)-nz).sum()
        agree = [z+weight*int(k) for z,k in zip(agree,counts)]
        positive = [z+weight*int(k) for z,k in zip(positive,nz)]
    best = max(agree)
    ties = [i for i,q in enumerate(agree) if q==best]
    winner = min(ties,key=lambda i:tuple(bank[i]))
    votes = sum(max(q,norm-q) for q in positive)
    return dict(recommended=winner,ties=len(ties),agreement=best/(512*norm),
                vote_agreement=votes/(512*norm),design_preds=Y.size)


def posterior(call,rows,stats,flip):
    n = len(rows)
    active = n<16
    labels = [y^flip for _,_,y in rows]
    old = int(labels==[answer([],0,a,b) for a,b,y in rows])
    base = dict(old=old,flip=flip,shortcut=flip,rows=n)
    if active:
        base.update(seed=761124+n-8,size=1024)
    else:
        base.update(sample=4096,design=512)
    if flip:
        count = 1024 if active else 1
        same(stats,dict(base,count=count,direct=0,delayed=0,digest=sha([[]]*count)),"polarity exclusion")
        return np.empty((0,6),int),1.
    native_log,pool = call(rows)
    q = {k:v for k,v in native_log.items() if k not in ("ties","recommended","agreement","vote_agreement")}
    a,b = q["sample_direct"],q["sample_delayed"]
    x,y = q["direct"],q["delayed"]
    require(x<=SIX and y<=SIX*RATIO,"support range")
    require(a+b==len(pool) and np.all((pool>=0)&(pool<168)),"sample range")
    require(np.all(np.diff(pool.astype(int)//6,axis=1)>0),"unordered pair collision")
    require((pool[:a]%6<2).all() and ((pool[a:]%6>=2).sum(1)==3).all(),"sample class")
    require((predictions(pool,features([r[:2] for r in rows]))==labels).all(),"sample witnesses")
    mass = RATIO*x+y
    if active:
        require(a==1024*bool(x) and b==1024*bool(y),"replacement")
        rng = Random(f"duo posterior/{base['seed']}")
        left,right = list(range(a)),list(range(a,a+b))
        rng.shuffle(left)
        rng.shuffle(right)
        keep = [(left if rng.randrange(mass)<RATIO*x else right).pop() for _ in range(1024)] if mass else []
    else:
        require(a==min(4096,x) and b==min(4096,y) and
                len(set(map(bytes,pool)))==len(pool),"no replacement")
        q.update(medoid(pool,a,x,y))
        keep = []
        if mass:
            i = q["recommended"]
            count = min(512,a+b)
            k = min(a,count-int(i>=a),max(round(count*RATIO*x/mass),count-b,int(i<a)))
            rng = Random(7945104)
            picks = rng.sample([j for j in range(a) if j!=i],k-int(i<a))
            picks += rng.sample([j for j in range(a,a+b) if j!=i],count-k-int(i>=a))
            rng.shuffle(picks)
            keep = [i,*picks]
    kept = pool[keep]
    d = sum(i<a for i in keep)
    base.update(q,kept_direct=d,kept_delayed=len(kept)-d,count=len(kept),
                digest=sha([[DECODE[e] for e in model] for model in kept]))
    actual = stats.copy()
    for key in ("agreement","vote_agreement"):
        if key in base:
            close(actual.pop(key),base.pop(key),key)
    same(actual,base,"inverse replay")
    prob = SIX*RATIO/(SIX*RATIO+mass) if old else 0.
    return kept,prob


def acquisition(call,rows,menu,design,stats,flip):
    bank,prob = posterior(call,rows,stats["inverse"],flip)
    close(stats["old"],prob,"old weight")
    Y = []
    for z in (menu,design):
        data = features(z)
        Y.append(np.vstack((data[0]>=0,predictions(bank,data))))
    full = np.column_stack(Y).astype(np.uint8)^flip
    same([stats["bills"],stats["programs"],stats["forecast"]],
         [full.size,len(full),sha(full.tobytes())],"forecast bytes")
    menu_bits = full[:,:len(menu)].astype(float)
    target_bits = full[:,len(menu):].astype(float)
    # Count votes by both possible replies. For a cell with mass m and signed
    # difference d between votes, the optimum number correct is (m+abs(d))/2.
    def weighted(v):
        return prob*v[0]+((1-prob)/max(1,len(bank)))*v[1:].sum(0)
    resp = weighted(menu_bits)
    close(stats["response"],resp,"active response")
    signed = 2*target_bits-1
    vote = weighted(signed)
    yes = prob*np.outer(menu_bits[0],signed[0])
    yes += ((1-prob)/max(1,len(bank)))*(menu_bits[1:].T@signed[1:])
    return .5+.5*(np.abs(yes)+np.abs(vote-yes)).mean(1)+.001*resp*(1-resp)


def transcript(call,record,g,f,public_data,buyer,design):
    opening,fixed,options,late = public_data
    menus = [opt+list(isolated()) for opt in options]
    log = record["session"]["log"]
    require(len(log)==8,"log length")
    def query(q):
        return [*q,answer(g,f,*q)]
    paid = list(map(query,opening))
    flip = paid[0][2]^1
    if buyer=="design":
        chooser = blind(opening,menus)
        expected = next(chooser)
    for t,step in enumerate(log):
        menu = {"fixed":[fixed[t]],"passive":options[t][:1]}.get(buyer,menus[t])
        j = step["pick"]
        require(type(j) is int and 0<=j<len(menu),"offer range")
        q = menu[j]
        pred = step["forecast"]
        if buyer=="active":
            expected = acquisition(call,paid,menu,design,pred,flip)
        else:
            same([pred["response"],pred["bills"]],[[answer([],flip,*v) for v in menu],len(menu)],"blind forecast")
        if buyer in ("active","design"):
            close(pred["value"],expected,"utility")
            require(int(np.argmax(pred["value"]))==j and expected[j]>=max(expected)-1e-12,"selected offer")
            if buyer=="design" and t<7:
                expected = chooser.send(j)
        else:
            require(pred["value"] is None,"unexpected utility")
        committed = dict(prefix=sha(paid),choices=sha(menu),pick=j,question=q,forecast=pred)
        same(step,dict(committed,seal=sha(committed)),"sealed request")
        paid.append(query(q))
    paid.extend(map(query,late))
    same(paid,record["paid"],"transcript")
    return paid,flip


def loss(m):
    return np.sum(m<0,axis=1)+.01*np.logaddexp(0,-.5*m).mean(axis=1)


def beam(x,m,info,uniform):
    paths = np.zeros((1,0),int)
    rng = np.random.default_rng(174315)
    variance = np.maximum(1,np.mean(x.astype(float)**2,axis=0))
    require(len(info["levels"])==6,"search depth")
    for depth,level in enumerate(info["levels"],1):
        used = np.zeros((len(paths),28),bool)
        for token in paths.T:
            used[np.arange(len(paths)),LABEL[token]] = True
        late = (paths>=56).sum(1)[:,None]+(np.arange(168)>=56)
        parents,edge = np.where((~used[:,LABEL])&((late==0)|((late<=3)&(late+6-depth>=3))))
        trials = np.sort(np.column_stack((paths[parents],edge)),axis=1)
        # Numeric order on the packed big-endian edge IDs equals lexicographic order.
        offsets = 8*np.arange(depth-1,-1,-1)
        packed = np.unique((trials<<offsets).sum(1))
        unique = (packed[:,None]>>offsets)&255
        z = m+sum(x[p] for p in unique.T)
        if depth<6:
            risk = np.logaddexp(0,-1.7*z/np.sqrt(variance*(6-depth))).sum(1)
        else:
            risk = loss(z)
        priorities = rng.random(len(unique)) if uniform else risk
        which = np.argsort(priorities,kind="stable")[:32]
        paths = unique[which]
        same([level["raw"],level["unique"],level["paths"]],[len(edge),len(unique),paths.tolist()],"beam expansion")
        close(level["cost"],risk[which],"beam risk")
    winner = int(np.argmin(risk[which]))
    same(info["k"],winner,"beam winner")
    return paths[winner]


@lru_cache(None)
def combos():
    return np.array([(i,j) for i,j in combinations(range(168),2) if LABEL[i]!=LABEL[j]])


def controls(rows,flip,log):
    n,x = features([q[:2] for q in rows])
    sign = np.array([2*(q[2]^flip)-1 for q in rows],np.int16)
    m = (n+.5)*sign
    terms = np.repeat(x.T,2,axis=0)*sign
    terms[::2] *= -1
    q = combos()
    first = log["library"]
    z = loss(np.vstack((m,m+terms,m+terms[q[:,0]]+terms[q[:,1]])))
    pick = int(z.argmin())
    same([first["count"],first["pick"]],[len(z),pick],"library ranking")
    close(first["loss"],z[pick],"library loss")
    winners = {"library":[] if not pick else [pick-1] if pick<=168 else q[pick-169]}
    X = terms[1::2].T.astype(float)
    w = np.zeros(84)
    for count in range(1,16):
        p = 1/(1+np.exp(np.clip(m+X@w,-40,40)))
        H = (X.T*(p*(1-p)))@X+4*np.eye(84)
        change = np.linalg.solve(H,X.T@p-4*w)
        w += change
        if abs(change).max()<1e-8:
            break
    used,path = set(),[]
    for j in np.argsort(-np.abs(w),kind="stable").tolist():
        if LABEL[2*j] not in used:
            used.add(LABEL[2*j])
            path.append(2*j+int(w[j]>0))
            if len(path)==6:
                break
    z = loss(np.vstack([m+terms[path[:k]].sum(0) for k in range(7)]))
    chosen = int(z.argmin())
    details = log["logit"]
    same([details["steps"],details["ranking"],details["selected"],details["coeff"]],
         [count,path,chosen,sha(w.astype("<f8").tobytes())],"ridge ranking")
    close(details["loss"],z,"ridge loss")
    winners["logit"] = path[:chosen]
    for key in ("random","beam"):
        winners[key] = beam(terms,m,log[key],key=="random")
    raw = {k:[E[i] for i in tokens] for k,tokens in winners.items()}
    if (m>0).all():
        same({k:log[k]["unprotected"] for k in CONTROL},raw,"safeguard")
        raw = {k:[] for k in CONTROL}
    return raw


def solve(call,record,rows,flip,n):
    log = record["solves"][str(n)]
    base = controls(rows,flip,log["controls"])
    pool,_ = posterior(call,rows,log["inverse"],flip)
    proposal = [DECODE[e] for e in pool[0]] if len(pool) else []
    old = all(answer([],flip,a,b)==v for a,b,v in rows)
    graphs = dict(base,start=[],inverse=[] if old else proposal,changed=proposal)
    same(record["frozen" if n==16 else "rebuilt"],graphs,"solver selections")
    if n==16:
        same(record["lock"],sha(graphs),"freeze")
        same(record["exports"],{k:sha(compile_bytes(v)) for k,v in graphs.items()},"exports")
    return graphs


def case(call,row):
    h,k = row["group"],row["kind"]
    g,f = laws(h)[k]
    public_data = public(h)
    design = list(stream(h,"design",128,10))
    same([row["graph"],row["flip"],row["public"],row["design"]],
         [g,f,sha(public_data),sha(design)],"source")
    require(set(row["paths"])==set(BUYERS),"buyers")
    deployed = {}
    for b,d in row["paths"].items():
        rows,flip = transcript(call,d,g,f,public_data,b,design)
        frozen = solve(call,d,rows[:16],flip,16)
        full = solve(call,d,rows,flip,32)
        before = dict(frozen,reference=g)
        after = dict(before,**{name+"32":z for name,z in full.items() if name!="start"})
        deployed[b] = (flip,{"16":before,"32":after})
    tests = [*stream(h,"goals",512,10),*stream(h,"balanced-goals",512,10,True)]
    require(len({tuple(encode(a,b)) for a,b in design+tests})==1152,"test overlap")
    words = [encode(a,b) for a,b in tests]
    labels = np.array([answer(g,f,a,b) for a,b in tests],np.uint8)
    same(row["goals"],sha(list(zip(words,labels.tolist()))),"held labels")
    cache = {}
    for cap in ("16","32"):
        fits,programs = 0,set()
        for b,(head,plans) in deployed.items():
            grades = {u:grade(z,head,tests,words,labels,cache) for u,z in plans[cap].items()}
            same(row["paths"][b]["scores"][cap],grades,"grade")
            programs.update(v["hash"] for v in grades.values())
            fits += len(grades)
        same({k:v for k,v in row["judge"][cap].items() if k not in ("cpu","all_cpu")},
             dict(frames=len(programs)*sum(map(len,words)),fits=fits,programs=len(programs)),"judge charges")


def paired(diff,m):
    import math
    x = np.array(diff,dtype=int)
    mean = sum(diff)/4096
    alpha = .05/(4*m)
    radius = math.sqrt(-math.log(alpha)/4)
    if not np.any(x):
        radius = min(radius,1-alpha**.125)
    interval = [round(100*v,5) for v in (mean,max(-1.,mean-radius),min(1.,mean+radius))]
    ci = None
    if len(set(diff))>1:
        # Distribution of the total of eight independent draws from eight groups.
        x -= x.min()
        histogram = np.ones(1,dtype=np.int64)
        for _ in range(8):
            extended = np.zeros(len(histogram)+x.max(),dtype=np.int64)
            for delta in x:
                extended[delta:delta+len(histogram)] += histogram
            histogram = extended
        require(int(sum(histogram))==8**8,"resample weight")
        bins = np.searchsorted(histogram.cumsum(),[.025*8**8,.975*8**8])
        ci = [round((int(i)+min(diff)*8)*100/4096,5) for i in bins]
    return [interval,ci]


def reconcile(data,summary):
    from collections import Counter
    cost,maximum = Counter(),Counter()
    for r in data:
        for key in ("peak","child"):
            maximum[key] = max(maximum[key],r[key])
        for key in ("cpu","wall"):
            cost[key] += r[key]
        for j in r["judge"].values():
            for key,val in j.items():
                cost["judge_"+key] += val
        for d in r["paths"].values():
            rows = d["paid"]
            cost["choices"] += len(rows)
            cost["plans"] += 2*len(rows)
            cost["time_slots"] += sum(len(a)+len(b) for a,b,v in rows)
            cost["buy_cpu"] += d["session"]["cpu"]
            for event in d["session"]["log"]:
                z = event["forecast"]
                cost["buy_ands"] += z.get("inverse",{}).get("mask_ands",0)
                cost["buy_preds"] += z["bills"]
            for cap,s in d["solves"].items():
                cost["solve_cpu"] += s["solve_cpu"]
                cost["controls_cpu"] += s["cpu"]
                for key in ("mask_ands","tested_words","popcounts","design_preds","recounts"):
                    cost["inverse_"+key] += s["inverse"].get(key,0)
                controls_log = s["controls"]
                cost["fixed"] += controls_log["library"]["count"]
                cost["logit"] += controls_log["logit"]["steps"]
                for method in ("random","beam"):
                    for z in controls_log[method]["levels"]:
                        for key in ("raw","unique"):
                            cost[method+"_"+key] += z[key]
                for a in d["scores"][cap].values():
                    for key in ("cells","nodes","bytes"):
                        maximum[key] = max(maximum[key],a[key])
    cost["binary_inputs"] = 8*cost["time_slots"]
    same(cost,summary["cost"],"cost totals")
    same(maximum,summary["maximum"],"size maxima")
    tables,diffs,brief = {},{},{}
    for k,b,n in product(KINDS,BUYERS,("16","32")):
        block = [r for r in data if r["kind"]==k]
        paths = [r["paths"][b] for r in block]
        inv = [d["solves"][n]["inverse"] for d in paths]
        key = "/".join((k,b,n))
        results = {}
        tables[key] = dict(programs=results,support=[[z["direct"],z["delayed"]] for z in inv],
                           votes=[z.get("vote_agreement") for z in inv],
                           medoid=[z.get("agreement") for z in inv],old=sum(z["old"] for z in inv))
        for m in paths[0]["scores"][n]:
            copies = 0
            entry = {"iid":[],"equal":[]}
            for r,d in zip(block,paths):
                truth = r["graph"]
                z = truth if m=="reference" else d["rebuilt"][m[:-2]] if m.endswith("32") else d["frozen"][m]
                copies += sorted(truth)==sorted(z)
                for q in entry:
                    entry[q].append(d["scores"][n][m][q])
            results[m] = dict(entry,copies=copies)
        suffix = "" if n=="16" else n
        target = "inverse"+suffix
        baseline = results[target]["iid"]
        for u in ["start",*(m+suffix for m in CONTROL)]:
            diffs[key+"/inverse-"+u] = [i-j for i,j in zip(baseline,results[u]["iid"])]
        if suffix:
            diffs[key+"/rebuild-frozen"] = [i-j for i,j in zip(baseline,results["inverse"]["iid"])]
        if b!="active":
            diffs[key+"/active-buyer"] = [r["paths"]["active"]["scores"][n][target]["iid"]-j
                                          for r,j in zip(block,baseline)]
        else:
            brief[k+"/"+n] = {m:sum(results[m]["iid"]) for m in ("start","beam"+suffix,target)}
    same(tables,summary["tables"],"summary tables")
    same({key:paired(x,len(diffs)) for key,x in diffs.items()},summary["paired"],"paired intervals")
    return dict(cases=len(data),groups=8,paid=cost["choices"],plans=cost["plans"],
                acquisitions=sum(len(d["session"]["log"]) for r in data for d in r["paths"].values()),
                fits=cost["judge_fits"],frames=cost["judge_frames"],programs_by_case_cap=cost["judge_programs"],
                tables=len(tables),contrasts=len(diffs),active_iid_of_4096=brief)


def audit(root,call=None):
    data = records(root)
    if call is None:
        call = native(root)
    for row in data:
        case(call,row)
    return reconcile(data,json.loads((root/"summary.json").read_bytes()))


if __name__=="__main__":
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else Path("matchup")
    print(canonical(audit(folder)).decode())
