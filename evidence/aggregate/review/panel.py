"""Independent reconstruction of the aggregate development panel."""
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import combinations_with_replacement, permutations
from math import comb, prod
from pathlib import Path
from random import Random
import json
import sys
import numpy as np

BUYERS = ("uniform","fixed","paired","variance","integrated")
LABELS = ("plain","select","store","keep","invert")
LAWS = LABELS[:3]
TRIPLES = tuple(permutations(range(12),3))
A,B,C = np.array(TRIPLES).T
NAMED = tuple(("plain",i,(i+1)%12,(i+2)%12) for i in range(12))
DICTIONARY = NAMED+tuple((name,*v) for name in LAWS[1:] for v in TRIPLES)
INDEX = {t:i for i,t in enumerate(DICTIONARY)}
OPEN = [(0,)*4,(4095,)*4]
CONTRAST = [(0,0,0,1365),(0,0,4095,1365)]


def check(ok,message):
    if not ok:
        raise ValueError(message)


def encoded(data):
    return json.dumps(data,sort_keys=True,allow_nan=False,separators=(",",":")).encode()


def digest(data):
    return sha256(data).hexdigest()


def load(path):
    data = path.read_bytes()
    obj = json.loads(data)
    check(data==encoded(obj),str(path))
    return obj


def words(seed,n,k):
    rng = Random(seed)
    return [tuple(rng.randrange(4096) for _ in range(k)) for _ in range(n)]


def systems(h):
    r = Random(807121+h)
    terms,flip = r.sample(TRIPLES,8),r.randrange(2)
    result = {law:([(law,*triple) for triple in terms],flip) for law in LAWS}
    return dict(result,keep=(NAMED[:8],0),invert=(NAMED[:8],1))


def physical(terms,w):
    # Independent forward scalar simulation, including initially empty storage.
    result = 0
    for law,a,b,c in terms:
        if law=="store":
            held = 0
            for x in w:
                if x>>b&1:
                    held = x>>a&1
            result += held & (w[-1]>>c)
        else:
            result += w[-1]>>(a if law=="plain" or w[-1]>>b&1 else c)&1
    return result


def atoms(words):
    x = np.asarray(words,dtype=np.uint16)
    col = np.arange(12,dtype=np.uint16)
    final = (x[:,-1,None]>>col)&1
    last = np.zeros_like(final)
    for mask in x.T:
        last = np.where((mask[:,None]>>col)&1,mask[:,None],last)
    select = np.where(final[:,B],final[:,A],final[:,C])
    store = final[:,C] & (last[:,B]>>A)
    return np.column_stack((final,select,store)).astype(float)


def ids(terms):
    return [t[1] if t[0]=="plain" else INDEX[tuple(t)] for t in terms]


def summary(f):
    # Exact without-replacement moments, keeping one copy of each plain flag.
    for x in (f[:,:12],f[:,12:1332],f[:,1332:]):
        p = x.mean(axis=1)
        r = (8*1312/(1319*x.shape[1]))**.5
        yield 8*p,(x-p[:,None])*r


def dynamic(rows):
    seen = {}
    return any(seen.setdefault(w[-1],v)!=v for w,v in rows)


def natural(rows):
    y = np.array([v for _,v in rows])
    return 8-y if rows[0][1] else y


class Posterior:
    """Whitened Gaussian update via Cholesky. No inversion of the covariance."""
    def __init__(self,rows):
        self.x = atoms([w for w,_ in rows])
        self.y = natural(rows)
        self.flip = rows[0][1]//8
        hidden = dynamic(rows)
        ll = []
        self.maps = []
        for i,(mu,z) in enumerate(summary(self.x)):
            l = np.linalg.cholesky(z@z.T+.05*np.eye(len(rows)))
            inv = np.linalg.solve(l,np.eye(len(rows)))
            resid = inv@(self.y-mu)
            self.maps.append((inv@z,resid))
            score = -.5*(resid@resid)-np.log(l.diagonal()).sum()
            ll.append(-np.inf if i<2 and hidden else score)
        p = np.exp(ll-np.max(ll))
        self.law = p/p.sum()

    def update(self,j,view):
        encoder,resid = self.maps[j]
        mu,z = view
        cross = z@encoder.T
        return mu+cross@resid,cross

    def mean(self,views):
        return sum(w*self.update(i,v)[0] for i,(v,w) in enumerate(zip(views,self.law)))

    def score(self,views,proxy,joints,integrated):
        parts = [self.update(j,v) for j,v in enumerate(views)]
        mean = sum(w*m for (m,k),w in zip(parts,self.law))
        var = np.zeros_like(mean)
        if integrated:
            cov = np.zeros((256,len(mean)))
        for j,((m,k),w) in enumerate(zip(parts,self.law)):
            if w:
                z = views[j][1]
                var += w*((m-mean)**2+(z*z).sum(1)-(k*k).sum(1))
                if integrated:
                    y,v = self.update(j,proxy[j])
                    cov += w*(joints[j]-v@k.T+np.outer(y,m-mean))
        var = np.clip(var,0,None)
        gain = (cov**2).mean(0)/(.05+var) if integrated else var
        return (8-mean if self.flip else mean),var,gain


def paired():
    r = Random(38190)
    history = []
    for i in range(30):
        a,b,c = [r.randrange(4096) for _ in range(3)]
        if i%4==0:
            c |= r.randrange(4096)
        elif i%4==1:
            b = 4095
        history.append((a,b,c))
        r.randrange(1,4095)
    contrasts = [1+sum(2<<(j%11) for j in (v+i for v in (1,3,4,5,9))) for i in range(11)]
    last = contrasts+[4095-x for x in contrasts]+[((x<<1)&4095)+(x>>11) for x in contrasts[:8]]
    return [p+(q,) for p,q in zip(history,last,strict=True)]


def fixed():
    # Offline candidate bank, then orthogonal projections rederived via Gram solves.
    rng = Random(7251)
    pool = []
    for j in range(1536):
        a,b,c = [rng.randrange(4096) for _ in range(3)]
        if j%4==0:
            c |= rng.randrange(4096)
        elif j%4==1:
            b = 4095
        pool.append((a,b,c,rng.randrange(1,4095)))
    blocks = list(summary(atoms(pool)))
    kernels = [z@z.T*(1319/(8*1312)) for _,z in blocks]
    chosen = []
    for t in range(30):
        value = np.ones(len(pool))
        for gram in kernels[int(t>=11):]:
            residual = gram.diagonal()
            if t:
                rows = gram[chosen]
                residual = residual-(rows*np.linalg.solve(rows[:,chosen],rows)).sum(0)
            value *= np.maximum(residual,0)
        value[chosen] = -1
        chosen.append(int(np.round(value,12).argmax()))
    return [pool[i] for i in chosen]


def forecasts(h,tapes,proxy,checks):
    pool = words(837121+h,128*28,4)
    for t in range(4,32):
        i = (t-4)*128
        options = pool[i:i+64]+[(a,b,4095,d) for a,b,c,d in pool[i+64:i+128]]
        views = list(summary(atoms(options)))
        joints = [z@u.T for (_,z),(_,u) in zip(proxy,views,strict=True)]
        for b in ("integrated","variance"):
            for k in LABELS:
                rows,actions = tapes[b,k]
                record = actions[t]["pred"]
                idx = record["order"]
                check(record["proposals"]==128 and options[idx]==rows[t][0],"pool")
                fit = Posterior(rows[:t])
                means,var,gain = fit.score(views,proxy,joints,b=="integrated")
                check(gain.max()-gain[idx]<1e-9,"wrong purchase")
                if int(gain.argmax())!=idx:
                    # Floating ties are resolved by the submitted arithmetic.
                    from lab.mixture import Forecast
                    chosen,_ = Forecast(rows[:t]).choose(options,b=="integrated")
                    check(chosen==idx,"tie order")
                    checks["tie_replays"] += 1
                expected = [*fit.law,means[idx],var[idx],gain[idx],np.sort(gain)[-2]]
                got = [*record["law"],record["count"],record["variance"],record["value"],record["runner"]]
                check(np.max(np.abs(np.subtract(expected,got)))<1e-8,"forecast")
                checks["adaptive_decisions"] += 1


def ridge(x,y):
    k = x.shape[1]
    # Lagrange system. The prior's linear coefficient is constant and
    # absorbed into the multiplier because the sum is constrained.
    m = np.ones((k+1,k+1))
    m[:-1,:-1] = x.T@x+np.eye(k)
    m[k,k] = 0
    return np.linalg.solve(m,np.r_[x.T@y,8])[:-1]


def rounded(total,flip):
    p = np.floor(np.clip(np.round(total,10),0,8)+.5).astype(int)
    return 8-p if flip else p


def proxy_order(fit,proxy,signals,scaled):
    mask = []
    mean = fit.mean(proxy)
    error = mean-mean.mean()
    for _ in range(16):
        gain = np.abs(error@scaled)
        gain[mask] = -np.inf
        mask.append(int(gain.argmax()))
        error = mean-signals[:,mask]@ridge(fit.x[:,mask],fit.y)
    return mask


@lru_cache(12)
def gather(c):
    return b'["gather",0,'+encoded([(v>>c)&1 for v in range(4096)])+b']'


@lru_cache(5000)
def compile_digest(terms):
    # Encode the canonical D01 wire stream without using the emitter.
    nodes,refs = [],{}
    def add(op,*args):
        key = (op,*args)
        if key not in refs:
            refs[key] = len(nodes)
            nodes.append(gather(args[0]) if op=="sensor" else encoded(key))
        return refs[key]
    add("input")
    off,on = add("constant",0),add("constant",1)
    def gate(i):
        return add("compare",add("sensor",i),on)
    slots,out = 0,off
    for i,(law,a,b,c) in enumerate(terms):
        check(law in LAWS and len({a,b,c})==3 and all(type(k) is int and 0<=k<12 for k in (a,b,c)),
              "predicate shape")
        value = add("sensor",a)
        if law=="select":
            value = add("select",gate(b),value,add("sensor",c))
        if law=="store":
            new = add("select",gate(b),value,add("read",slots))
            add("write",slots,new)
            value = add("select",gate(c),new,off)
            slots += 1
        out = add("combine",out,add("affine",value,1<<i,0))
    check(1<=len(terms)<=16 and slots<=32 and len(nodes)<=256,"graph limits")
    raw = (b'{"initial":'+encoded([0]*slots)+b',"nodes":['+b','.join(nodes)+
           b'],"out":'+encoded(out)+b'}')
    return digest(raw),len(raw)


@lru_cache(1)
def profiles():
    keys = np.array(list(combinations_with_replacement(range(12),8)),dtype=np.int16)
    return np.stack([(keys==i).sum(1) for i in range(12)],axis=1).astype(np.int16)


def plain_match(x,y):
    bank = profiles()
    tested = 0
    for q,z in zip(x.astype(np.int16),y):
        tested += len(bank)
        bank = bank[bank@q==z]
        if not len(bank):
            break
    stats = dict(tested=tested,profiles=75582,feasible=len(bank),complete=True)
    if not len(bank):
        return stats,None
    best = max(bank,key=lambda p:prod(comb(110,int(i)) for i in p))
    terms = tuple(("plain",*TRIPLES[110*a+i]) for a,m in enumerate(best) for i in range(m))
    return {**stats,"chosen":0},terms


def sparse_cost(c,terms,rows,fit,budget):
    n = len(rows)-2
    check(len(set(terms))==len(terms)==8 and terms==tuple(sorted(terms)) and
          len({t[0] for t in terms})==1,"physical terms")
    raw = fit.x[:,ids(terms)].sum(1)
    loss = int(((raw-fit.y)**2).sum())
    check(c["budget"]==budget and c["complete"] is False and c["fit"]==(loss==0)
          and c["loss"]==loss and c["rows"]==c["probes"]==n+2,"fit")
    x,y = fit.x[2:],fit.y[2:]
    static_refuted = dynamic(rows[2:])
    methods = c["methods"]
    widths = {"plain":12,"select":1320,"store":1320}
    work = sims = steps = 0
    feasible = []
    for law,start in zip(LAWS,(0,12,1332)):
        stat = methods[law]
        if law!="store" and static_refuted:
            check(stat=={"inconsistent_final_mask":True},"static exclusion")
            continue
        signals = x[:,start:start+widths[law]]
        sims += signals.size
        steps += signals.size*(4 if law=="store" else 1)
        work += sum(stat.get(key,0) for key in
                    "tested expansions pairs atom_scans pair_trials links replacements".split())
        if law=="plain":
            expected,selected = plain_match(signals,y)
            check(expected==stat,"histogram enumeration")
            if selected is not None:
                check(selected==terms and len(methods)==1,"plain selection")
                feasible.append((0,-1e6,"plain"))
                break
            continue
        allowed = np.all(signals[y==0]==0,axis=0)&np.all(signals[y==8]==1,axis=0)
        mu = signals.mean(1)
        z = signals-mu[:,None]
        gram = z@z.T/1320+.025*np.eye(n)
        error = y-8*mu
        penalty = np.linalg.slogdet(gram)[1]+error@np.linalg.solve(gram,error)/8
        check(not stat["complete"] and int(allowed.sum())==stat["eligible"] and
              abs(stat["gaussian"]-penalty)<1e-7,"sparse prefilter")
        if stat["eligible"]<8:
            check(stat["stop"]=="insufficient_atoms","eligibility")
            continue
        codes = (1<<np.arange(n))@signals[:,allowed]
        m = stat["signatures"]
        mult = np.unique(codes,return_counts=True)[1]
        check(len(mult)==m and stat["atom_scans"]==m*stat["prefixes"],"signature scans")
        count = m*(m-1)//2+int((mult>1).sum()) if stat["frontier"] else 0
        check(stat["pairs"]==count and stat["lookups"]<=stat["pair_trials"]<=2500000*budget+1,
              "sparse pair count")
        stop = ("no_prefix" if not stat["frontier"] else "pair_limit" if stat["pair_trials"]>2500000*budget
                else "candidate_limit" if stat["returned"]==24 else "bounded")
        check(0<=stat["frontier"]<=12000*budget and 0<=stat["returned"]<=24 and
              stat["stop"]==stop,"cap")
        if stat["returned"]:
            feasible.append((stat["best_loss"],stat["gaussian"],law))
    check(c["fallback"]==(not feasible),"fallback")
    if feasible:
        best,_,chosen = min(feasible)
        check(chosen==terms[0][0] and best==loss and
              0<=methods[chosen]["chosen"]<methods[chosen].get("returned",1),"choice")
    else:
        sims += 12*n
        steps += 12*n
        check(terms==tuple(("plain",*TRIPLES[110*j]) for j in range(8)),"default")
    check((work,sims,steps)==(c["work"],c["simulations"],c["steps"]),"bill")


def mark(y,guess):
    return dict(predictions="".join(map(str,guess)),hits=int((y==guess).sum()),
                absolute=int(np.abs(y-guess).sum()))


def grade(actual,terms,m,target,y,measured,flip):
    indices = ids(terms)
    x = measured.x[:m,indices]
    weight = ridge(x,measured.y[:m])
    check(actual["flip"]==flip and np.max(np.abs(weight-actual["head"]))<1e-9,"refit")
    received = measured.y[:m]
    fitted = int(np.sum(rounded(x@weight,0)==received))
    scores = mark(y,rounded(target[:,indices]@weight,flip))
    check(actual==dict(scores,measured=fitted,head=actual["head"],flip=flip),"independent scores")
    return dict(hits=scores["hits"],absolute=scores["absolute"],measured=fitted)


def receipts(folder,h,systems,menus,checks,times):
    tapes = {}
    for b in BUYERS:
        for k,(truth,flip) in systems.items():
            data,charge = load(folder/"obs"/f"{h}-{k}-{b}.json")
            check(len(charge)==3 and min(charge)>0,"acquisition costs")
            times[b,k]["acquire"] += charge[0]
            rows = []
            check(data["observations"]==len(data["rows"])==32 and data["presses"]==128,"pressure")
            for (w,y),a in zip(data["rows"],data["actions"],strict=True):
                check(len(w)==4 and all(type(x) is int and 0<=x<=4095 for x in w),"question")
                u = tuple(w)
                pred = a["pred"]
                check(a["pre"]==digest(encoded([rows,u,pred])),"action prefix digest")
                if len(rows)<len(menus[b]):
                    check(not pred and u==menus[b][len(rows)],"fixed word")
                expected = physical(truth,u)
                check(type(y) is int and y==(8-expected if flip else expected),"reading")
                rows.append((u,y))
            checks["observations"] += len(rows)
            checks["repeated_calls"] += len(rows)-len({w for w,y in rows})
            tapes[b,k] = rows,data["actions"]
    return tapes


def compare_record(record,rows,buyer,truth,target,true_y,proxies,total,checks):
    proxy,features,scaled,goal_stats = proxies
    flip = truth[1]
    check(record["paid"]==digest(encoded(rows)),"pilot binding")
    data = Posterior(rows)
    check(data.flip==flip,"coding")
    checks["tapes"] += 1
    scores = defaultdict(list)
    for n in (16,32):
        step = record[str(n)]
        fitted = data if n==32 else Posterior(rows[:n])
        check(np.max(np.abs(fitted.law-step["belief"]))<1e-9,"posterior")
        unbound = mark(true_y,rounded(fitted.mean(goal_stats),flip))
        check(step["unconstrained"]==unbound,"unrestricted")
        for k in ("hits","absolute"):
            total[f"{n}-{n}-unrestricted-{k}"] += unbound[k]
        scores["unrestricted"].append(unbound["hits"])
        selected = proxy_order(fitted,proxy,features,scaled)
        proposals = {"project"+str(j):tuple(DICTIONARY[i] for i in selected[:j]) for j in (8,16)}
        proposals.update(raw=NAMED,installed=NAMED[:8])
        solvers = {"hard":1,"expanded":10} if buyer=="integrated" else {"hard":1}
        check(set(step["graphs"])==set(proposals)|set(solvers) and set(step["cost"])==set(solvers),
              "arm coverage")
        for name,program in step["graphs"].items():
            terms = tuple(map(tuple,program["terms"]))
            if name in proposals:
                check(terms==proposals[name],"projection terms")
            else:
                sparse_cost(step["cost"][name],terms,rows[:n],fitted,solvers[name])
                checks["sparse_receipts"] += 1
            check(compile_digest(terms)==(program["raw"],program["size"]),"program hash")
            checks["committed_graphs"] += 1
            check(set(program["score"])==({"16","32"} if n==16 else {"32"}),"phase coverage")
            for m in (16,32) if n==16 else (32,):
                verified = grade(program["score"][str(m)],terms,m,target,true_y,data,flip)
                checks["graph_grades"] += 1
                scores[name].append(verified["hits"])
                for metric,v in verified.items():
                    total[f"{n}-{m}-{name}-{metric}"] += v
        for m in (16,32) if n==16 else (32,):
            total[f"{n}-{m}-physical"] += int(step["cost"]["hard"]["fit"])
    return scores


def validate_keys(folder):
    matched = Counter()
    for b in (*BUYERS,"set"):
        key = folder/("pilot" if b=="set" else "obs")/(b+".key")
        for source,expected in load(key).items():
            raw = Path(source).read_bytes()
            if digest(raw)==expected:
                matched["match"] += 1
            else:
                check(b=="fixed" and source=="aggregate/count_design.py" and
                      expected==digest(raw+b"\n"),"unexpected source change")
                matched["fixed_extra_final_newline"] += 1
    return matched


def run(folder):
    checks = Counter()
    match = validate_keys(folder)
    totals,times = defaultdict(Counter),defaultdict(Counter)
    points,conditions = defaultdict(list),defaultdict(list)
    menus = dict(fixed=OPEN+fixed(),paired=OPEN+paired(),integrated=OPEN+CONTRAST,variance=OPEN+CONTRAST)
    features = atoms(words(847121,256,8))
    centered = features-features.mean(axis=0)
    scaled = centered/np.linalg.norm(centered,axis=0)
    proxy = list(summary(features))
    for h in range(16):
        actual = systems(h)
        menus["uniform"] = OPEN+words(827121+h,30,4)
        tapes = receipts(folder,h,actual,menus,checks,times)
        forecasts(h,tapes,proxy,checks)
        journeys = words(817121+h,256,8)
        target = atoms(journeys)
        goals = list(summary(target))
        for k,(terms,flip) in actual.items():
            y = np.array([physical(terms,q) for q in journeys])
            check(np.array_equal(y,target[:,ids(terms)].sum(1)),"terminal semantics")
            if flip:
                y = 8-y
            for b in BUYERS:
                rows,_ = tapes[b,k]
                result,charge = load(folder/"pilot"/f"{h}-{k}-{b}.json")
                check(set(charge)=={"peak_kib","fit16","fit32","judge","wall"} and
                      all(np.isfinite(v) and v>0 for v in charge.values()),"cost units")
                times[b,k].update({a:charge[a] for a in ("fit16","fit32","judge")})
                scores = compare_record(result,rows,b,actual[k],target,y,
                                        (proxy,features,scaled,goals),totals[b,k],checks)
                for method,v in scores.items():
                    points[b,k,method].append(v)
                if k in ("store","select"):
                    for m in (16,32):
                        body = result[str(m)]
                        conditions[b,k,m].append((dynamic(rows[:m]),
                            body["graphs"]["hard"]["terms"][0][0]==k,body["cost"]["hard"]["fit"]))
    report = {b+"-"+k:dict(scores=table,cpu={j:round(t,4) for j,t in times[b,k].items()})
              for (b,k),table in totals.items()}
    check(encoded(report)+b"\n"==Path("aggregate/report.json").read_bytes(),"report completeness")
    return digest(encoded(report)),checks,match,points,conditions


def contrast(values):
    x = np.array(values)
    signs = x[:,1:]-x[:,:-1]
    return dict(hits=x.sum(0).tolist(),wins=(signs>0).sum(0).tolist(),
                ties=(signs==0).sum(0).tolist())


def report(digest_report,checks,match,points,conditions):
    compact = {}
    for k in ("select","store"):
        table = {}
        for b in BUYERS:
            score = contrast(points[b,k,"hard"])
            for i,n in enumerate((16,32)):
                stat = np.array(conditions[b,k,n],int)
                score[str(n)] = stat.sum(0).tolist()
            if b=="integrated":
                score["expanded"] = contrast(points[b,k,"expanded"])
            else:
                delta = np.array(points[b,k,"hard"])-np.array(points["integrated",k,"hard"])
                score["beats_integrated"] = (delta>0).sum(0).tolist()
            table[b] = score
        compact[k] = table
    return dict(hard=compact,checks=checks,source_keys=match,report_payload=digest_report)


if __name__=="__main__":
    print(encoded(report(*run(Path(sys.argv[1])))).decode())
