"""Offline judgment of the measurement panel. No inference or training job."""
from collections import Counter
import json
if __package__:
    from . import deployed as d
    from . import inspection as a
else:
    import deployed as d
    import inspection as a
from grade import inference
import numpy as np


GROUPS=range(100,108)
BUYERS=("passive","coded","active","replay","coverage","direct","disagree","plan","pair",
        "credit","single","early","zero","shifted","blind")
RAW=("start","library","random","local","pooled","dense","cluster","exact","soft")
EXPOSE=("pooled","dense","cluster","exact","soft")
METHODS=RAW+tuple("raw_"+k for k in EXPOSE)
CAPS=(16,32)
require=d.require
same=d.same
sha=d.sha


def training(h):
    blocks,(early,late)=d.unpack((d.ROOT/f"lessons-{h-100}.xz.b64").read_bytes())
    require(all(v["h"]==h-100 for v in [*blocks,early,late]),"history identity")
    same((early["stop"],late["stop"],early["digests"],early["blocks"]+late["blocks"]),
         (100,1000,late["initial"],[b["state"] for b in blocks]),"weight links")
    return dict(zip(("credit","shifted","blind","early","zero"),
                    [*late["digests"],early["digests"][0],early["initial"][0]],strict=True))


def fixed(h):
    base=a.stream(h,"start",7,16)
    opening=[[192]*32]+[a.encode(q,[1]*16) for q in base]
    coded=[a.encode(base[0],[2]*16,False)]+[a.encode(q) for q in a.stream(h,"coded",7,4)]
    perm=np.random.default_rng(881324).permutation(192).tolist()
    cover=np.array(perm+perm[:64]).reshape(8,32).tolist()
    plans={"passive":a.stream(h,"passive",8),"coded":coded,"coverage":cover,"replay":opening}
    return opening,plans,a.stream(h,"late",16)


def purchases(h,kind,b,ref,flip,expected_weights,words,path):
    before,after=path["before"],path["after"]
    for row in (before,after):
        same((row["group"],row["kind"],row["buyer"]),(h,kind,b),"identity")
    same(before["weights"],expected_weights,"buyer weights")
    require(after["seal"]==sha(before),"purchase seal")
    full=after["paid"]
    same(before["paid"],full[:16],"frozen prefix")
    require(len(full)==32 and len(before["log"])==8,"purchase count")
    q,y=zip(*full)
    opening,plans,late=words
    same((q[:8],q[16:]),(opening,late),"opening or late")
    if b in plans:
        same(q[8:16],plans[b],"fixed plan")
    for word,value in full:
        require(type(word) is list and len(word)==32 and all(type(j) is int and 0<=j<=192 for j in word),
                "duration or token")
        true=d.reading(ref,word)
        require(type(value) is int and value==(64-true if flip else true),"purchase response")
    gap=0
    for j,z in enumerate(before["log"],8):
        act=z["decision"]
        same((sha(act),sha(full[:j]),q[j],flip),
             (z["seal"],act["prefix"],act["question"],act["head"]),"sealed question")
        hist=act["expected"]
        require(len(hist)==33 and min(hist)>=0 and abs(sum(hist)-1)<1e-7,"histogram")
        same(hist[64-y[j] if flip else y[j]],z["prob"],"realized probability")
        gap+=int(z["prob"]==0)
    return full,gap


def controls(log,specs,rows):
    # Follow the archived winning indices and each swap directly. This
    # checks admissibility and cost without launching a fresh search.
    targets=np.array([v for _,v in rows])
    q=np.array([w for w,_ in rows])
    moves=[(j,x) for order in ((0,4,8,12),(12,8,4,0)) for j in (0,1) for x in order]
    count=0
    best=None
    for kind in ("library","random"):
        paths,_=a.baseline(kind)
        e=log[kind]
        index=e["chosen"]
        require(e["size"]==len(paths) and 0<=index<2*len(paths) and len(e["starts"])==2,"control bank")
        count+=2*len(paths)
        seeds=[]
        for m,u in enumerate(e["starts"]):
            init=u["index"]
            require(0<=init<len(paths),"initializer")
            seeds.append((u["loss"],2*init+m))
            bands=[p[:] for p in paths[init]]
            candidates=[bands.copy()+[m]]
            costs=[u["loss"]]
            trace=u["trace"]
            require(0<len(trace)<=16,"local steps")
            for t,(side,col,size,pick,loss) in enumerate(trace):
                require((side,col)==moves[t] and 0<=loss<=costs[-1],"step")
                curve=bands[side]
                alts=a.replacements(curve[col-1] if col else None,curve[col+4] if col!=12 else None)
                require(size==len(alts) and 0<=pick<size,"replacement")
                bands[side]=curve[:col]+alts[pick].tolist()+curve[col+4:]
                candidates.append(bands.copy()+[m])
                costs.append(loss)
                count+=size
            same(a.score(d.predict(candidates,q),targets).tolist(),costs,"local path losses")
            require(0 not in costs[1:-1] and (costs[-1]==0 or len(trace)==16),"stopping")
            if best is None or costs[-1]<best[0]:
                best=costs[-1],candidates[-1]
        require(index==min(seeds)[1],"baseline tie")
        same(specs[kind],paths[index//2]+[index%2],"control selection")
    same((log["candidates"],log["best"],specs["local"]),(count,*best),"control winner")


def particle(f,norm,bill):
    s=f["solver"]
    bank,w=f["programs"],f["mass"]
    a.check_bank(norm,bank,w,s,False)
    require(s["fast"] is False and s["rows"]==len(norm) and s["minimum"]>=0 and
            s["unresolved"]==bool(s["minimum"]) and s["capped"]==bool(s["limits"])
            and s["compressed"]==(s["unique"]>len(bank))
            and s["readings_scored"]==2*len(norm)*s["scored"],"particle book")
    same((s["effective"],s["mode1_mass"]),
         (1./sum(p*p for p in w),sum(p for p,z in zip(w,bank) if z[2])),"mass diagnostics")
    scores,den,signatures=a.rank(bank,w)
    j=s["selected"]
    require(0<=j<len(bank) and signatures==s["signatures"] and
            s["predictions"]==len(bank)*(len(bank)-1)//2,"agreement ranking")
    loss=(max(scores)-scores[j])/den
    require(loss<=1e-12 and abs(scores[j]/den-s["agreement"])<=1e-12,"agreement")
    same(bank[j],f["raw"]["pooled"],"picked particle")
    mu,lag=d.moments(bank,w)
    same(f["raw"]["dense"],d.dense(mu,lag),"full table")
    same((f["raw"]["cluster"],f["cluster_steps"]),d.partition(mu,lag,False),"projected table")
    bill.update(suboptimal_at_machine_precision=int(loss>0),ties=int(scores.count(max(scores))>1),
                particle_unresolved=int(s["unresolved"]),pair_checks=s["predictions"],
                particle_capped=int(s["capped"]),retained=len(bank))
    return set(map(a.identity,bank))


def programs(f,paid,ref,bill):
    norm,flip,old=d.calibrated(paid)
    same((f["head"],f["keep"],f["paid"]),(flip,old,sha(paid)),"normalization")
    specs=f["raw"]
    same((sorted(specs),specs["start"]),(sorted(RAW),d.OLD),"method coverage")
    controls(f["control"],specs,norm)
    elements=particle(f,norm,bill)
    y=np.array([v for w,v in norm])
    q=np.array([w for w,v in norm])
    for name in ("soft","exact"):
        aux=f[name]
        same((aux["head"],aux["keep"],aux["paid"],aux["spec"],aux["hash"],aux["raw_hash"]),
             (flip,old,sha(paid),specs[name],f["hashes"][name],f["hashes"]["raw_"+name]),"auxiliary receipt")
        pred=specs[name]
        if pred is None:
            require(name=="exact" and aux["errors"] is None,"missing output")
        else:
            v=d.direct(d.matrix(pred),q) if name=="soft" else d.predict([pred],q)[0]
            require(int(a.score(v,y))==aux["errors"],"paid SSE")
            if name=="soft":
                same((int(np.count_nonzero(v-y)),int(abs(v-y).sum())),
                     (aux["stats"]["paid_misses"],aux["stats"]["paid_absolute"]),"soft fit")
    constrained=a.witnesses(f["exact"],norm)
    ex=f["exact"]["stats"]
    truth=a.identity(ref)
    if ex["complete"]:
        require(truth in constrained and (f["solver"]["minimum"] or elements<=constrained),"complete contradiction")
    bill.update(unique_fits=1,complete=int(ex["complete"]),witnesses=len(constrained),
                missing_inverse=int(specs["exact"] is None),protected=int(old),
                solver_scored=f["solver"]["scored"],solver_readings=f["solver"]["readings_scored"],
                control=f["control"]["candidates"],exact_trials=ex["trials"],z3_units=ex["z3_units"])
    arms={name:d.OLD if old else g for name,g in specs.items()}
    arms.update({"raw_"+name:specs[name] for name in EXPOSE})
    return arms


def link(path,b,cap,fits,seen):
    stage,choice=("before","lock") if cap==16 else ("after","late")
    r=path[stage]
    rows=r["paid"]
    key=sha(rows)
    require(key in fits,"missing shared fit")
    prior=seen.setdefault(key,b)
    same(r[choice],dict(owner=prior,paid=key,seal=sha(fits[key])),"fit seal or first owner")
    return key


def treatment(history,b,menus):
    for j,entry in enumerate(history["log"],8):
        c=entry["decision"]
        offers={"passive":1,"coded":1,"coverage":1,"replay":1,"active":482,"direct":483}.get(b,773)
        require(c["count"]==offers,"offer count")
        if offers!=773:
            continue
        for stage,num in (("common",579),("final",194)):
            s=c[stage]
            require(s["count"]==num and s["horizon"]==1+int(j<15 and b not in ("single","plan"))
                    and 0<=s["pick"]<num,"choice coverage")
        if b!="blind":
            key=c["prefix"]
            snapshot=(c["bank"],c["weights"],c["menu"])
            same(snapshot,menus.setdefault(key,snapshot),"mismatched opportunities")
        # Reconstruct the final set of edits and link the selected token.
        q=c["first"]
        require(len(q)==32 and all(type(x) is int and 0<=x<=192 for x in q),"candidate")
        counts=Counter(i for i in q if i<192)
        hot=min(counts,key=lambda x:(-counts[x],x)) if counts else 192
        family=[q]+[[i if x==hot else x for x in q] for i in range(193)]
        same((sha(family),family[c["final"]["pick"]]),(c["edits"],c["question"]),"final edit")


def opportunities(cases):
    # Count only decisions on an actually shared paid prefix. Different
    # later questions along diverging trajectories need their own tally.
    out={}
    for case in cases:
        ref=case["paths"]["credit"]["before"]
        for name,path in case["paths"].items():
            rival=path["before"]
            item=Counter()
            for j,(left,right) in enumerate(zip(ref["log"],rival["log"],strict=True),8):
                u,v=left["decision"],right["decision"]
                same_prefix=(ref["paid"][:j]==rival["paid"][:j])
                require(same_prefix==(u["prefix"]==v["prefix"]),"prefix collision")
                same_menu=same_prefix and u["menu"]==v["menu"]
                different=u["question"]!=v["question"]
                item.update(questions=1,from_credit=int(different),shared_prefix=int(same_prefix),
                            same_menu=int(same_menu),different_choice=int(same_menu and different),
                            first_choice=int(same_menu and u["first"]!=v["first"]))
            out[case["kind"]+"/"+name]=item
    return out


def crosscheck(cases):
    common={}
    blind={}
    for r in cases:
        for b,path in r["paths"].items():
            treatment(path["before"],b,common)
            if b=="blind":
                for j,e in enumerate(path["before"]["log"]):
                    view={k:e["decision"][k] for k in ("question","bank","weights","expected","inputs","menu")}
                    same(view,blind.setdefault(j,view),"blind invariance")
    return len(common)


def read_group(h):
    blob=(d.ROOT/f"market-{h}.xz.b64").read_bytes()
    cases=d.unpack(blob)
    same([(r["group"],r["kind"]) for r in cases],[(h,k) for k in d.KINDS],"panel")
    return cases,sha(blob)


def grade(z,words,target,flip,vm):
    # The register reader accepts the original physical counter by default.
    # Extend its independent VM cache to both laws and arbitrary legal bands.
    if type(z) is list and sha(z) not in vm:
        code=d.build_vm(z)
        result,n,c=d.evaluate(code,words)
        require(np.array_equal(d.predict([z],words)[0],result),"physical D01")
        vm[sha(z)]=(sha(code),len(code),n,c,result)
    return d.grade(z,words,target,flip,vm)


def status(f,ref):
    s=f["solver"]
    truth=a.identity(ref)
    empirical={a.identity(z) for z,w in zip(f["programs"],f["mass"]) if w>0}
    ex=f["exact"]["stats"]
    feasible=set(map(a.identity,ex["witnesses"]))
    exact=f["exact"]["spec"]
    return dict(in_bank=int(truth in empirical),selected=int(a.identity(f["raw"]["pooled"])==truth),
                witnesses=len(feasible),complete=int(ex["complete"]),ambiguous=int(len(feasible)>1),
                unique=int(ex["complete"] and len(feasible)==1),missing=int(not feasible),
                mixed=int(len({m for _,m in empirical})>1),exact_present=int(truth in feasible),
                exact_chosen=int(exact is not None and a.identity(exact)==truth),
                training_error=s["minimum"],solver_cap=int(s["capped"]))


def tally(entries,meter):
    # Work with exact integer counts by group before converting to percentages.
    cells={}
    deltas={}
    for key,z in entries.items():
        k,b,cap=key.split("/")
        methods={}
        for m in METHODS:
            methods[m]=dict(iid=[r[m+"_iid"] for r in z],smooth=[r[m+"_smooth"] for r in z],
                            absolute=sum(r[m+"_iid_abs"] for r in z),
                            structured_absolute=sum(r[m+"_smooth_abs"] for r in z),
                            missing=sum(r[m+"_missing"] for r in z))
        cells[key]=dict(arms=methods,truth=[r["truth"] for r in z])
        if b!="credit":
            deltas["buyer/"+key]=[i["pooled_iid"]-j["pooled_iid"]
                                    for i,j in zip(entries[f"{k}/credit/{cap}"],z)]
        else:
            frozen=entries[f"{k}/credit/16"]
            for m in RAW:
                if cap=="32" or m!="pooled":
                    deltas[f"lock/{key}/{m}"]=[i["pooled_iid"]-j[m+"_iid"] for i,j in zip(frozen,z)]
    require(len(deltas)==180,"comparison count")
    paired={k:inference(v,len(deltas)) for k,v in deltas.items()}
    report=json.loads((d.ROOT/"tally.json").read_bytes())
    same(cells,report["cells"],"reported scores")
    same(paired,report["paired"],"paired comparisons")
    for key,our in (("unique_fits","unique_fits"),("judge_fits","appearances"),
                    ("judge_frames","frames"),("judge_programs","programs"),
                    ("solver_scored","solver_scored"),("solver_readings","solver_readings"),
                    ("control","control"),("exact_trials","exact_trials"),("z3_units","z3_units")):
        require(report["bill"][key]==meter[our],"reported "+key)
    for k in d.KINDS:
        for b in BUYERS:
            act=report["actions"][f"{k}/{b}"]
            same((act["paths"],act["questions"],act["zero"]),
                 (8,64,sum(v["surprises"] for v in entries[f"{k}/{b}/16"])),"support tally")
    return paired


def grade_case(r,weights,schedule,words,vm,meter,shared,blind):
    h,k=r["group"],r["kind"]
    ref,flip=d.source(h,k)
    target=np.array([d.reading(ref,q) for q in words])
    if flip:
        target=64-target
    goals=sha(list(zip(words.tolist(),target.tolist())))
    same((r["ref"],r["head"],r["goals"],sorted(r["paths"])),
         (ref,flip,goals,sorted(BUYERS)),"case source")
    sets={16:set(),32:set()}
    seen={}
    judged={}
    fits=r["fits"]
    values={}
    for b in BUYERS:
        p=r["paths"][b]
        tape,gap=purchases(h,k,b,ref,flip,weights,schedule,p)
        treatment(p["before"],b,shared)
        if b=="blind":
            for j,e in enumerate(p["before"]["log"]):
                view={name:e["decision"][name] for name in ("question","bank","weights","expected","inputs","menu")}
                same(view,blind.setdefault(j,view),"blind path discrepancy")
        meter.update(paths=1,purchases=len(tape),symbols=len(tape)*32,decisions=8)
        scores={"reference":grade(ref,words,target,flip,vm)}
        same((scores["reference"]["iid"],scores["reference"]["smooth"]),([512,0],[512,0]),"reference")
        same(sorted(p["scores"]),["16","32"],"score caps")
        for cap in CAPS:
            key=link(p,b,cap,fits,seen)
            f=fits[key]
            if key not in judged:
                arms=programs(f,tape[:cap],ref,meter)
                result={name:grade(z,words,target,flip,vm) for name,z in arms.items()}
                same({name:v["hash"] for name,v in result.items()},f["hashes"],"export receipt")
                judged[key]=result
            else:
                meter["reused_fit"]+=1
            result=judged[key]
            suffix="" if cap==16 else "32"
            scores.update({name+suffix:grade for name,grade in result.items()})
            same(scores,p["scores"][str(cap)],"D01 judge including reloads")
            meter.update(appearances=len(scores),missing=sum(v.get("missing",False) for v in scores.values()))
            sets[cap].update(v["hash"] for v in scores.values() if v["hash"] is not None)
            z=Counter(paths=1,protected=int(f["keep"]),surprises=gap,unresolved=int(f["solver"]["unresolved"]),
                      complete=int(f["exact"]["stats"]["complete"]),missing=int(f["raw"]["exact"] is None),
                      truth_retained=int(a.identity(ref) in set(map(a.identity,f["programs"]))),
                      truth_selected=int(a.identity(ref)==a.identity(f["raw"]["pooled"])))
            z["truth"]=status(f,ref)
            z["truth_retained"]=z["truth"]["in_bank"]
            for name,entry in result.items():
                z[name+"_missing"]=int(entry.get("missing",False))
                for tag in ("iid","smooth"):
                    z[name+"_"+tag]=entry[tag][0]
                    z[name+"_"+tag+"_abs"]=entry[tag][1]
            values[k,b,cap]=z
    same(sorted(seen),sorted(fits),"unlinked or absent fit")
    for cap,table in sets.items():
        j=r["judge"][str(cap)]
        size=len(table)
        expected_count=len(BUYERS)*(1+len(METHODS)*(cap//16))
        same((j["fits"],j["programs"],j["frames"]),(expected_count,size,size*1024*48),"charged work")
        meter.update(programs=size,frames=size*1024*48)
    return values


def group(h):
    cases,digest=read_group(h)
    schedule=fixed(h)
    words=np.asarray(d.goals(h))
    weights=training(h)
    memo,shared,blind={},{},{}
    meter=Counter()
    cells={}
    for r in cases:
        cells.update(grade_case(r,weights,schedule,words,memo,meter,shared,blind))
    meter.update(unique_group_plans=len(memo),distinct_common_prefixes=len(shared))
    return dict(group=h,digest=digest,charges=meter,opportunities=opportunities(cases),
                cells={"/".join(map(str,t)):z for t,z in cells.items()})


def summarize(groups):
    same([g["group"] for g in groups],list(GROUPS),"group coverage")
    manifest="".join(f"{g['digest']}  strata/market-{g['group']}.xz.b64\n" for g in groups)
    require((d.ROOT/"market.sha256").read_text()==manifest,"market archive commitments")
    meter=Counter()
    entries={}
    shared={}
    for g in groups:
        for key,v in g["opportunities"].items():
            shared.setdefault(key,Counter()).update(v)
        meter.update(g["charges"])
        for name,v in g["cells"].items():
            entries.setdefault(name,[]).append(v)
    require(len(entries)==len(d.KINDS)*len(BUYERS)*2 and all(len(v)==8 for v in entries.values()),
            "all methods and budgets")
    require(meter["paths"]==480 and meter["unique_fits"]+meter["reused_fit"]==960
            and meter["appearances"]==21120,"panel coverage")
    paired=tally(entries,meter)
    report=json.loads((d.ROOT/"tally.json").read_bytes())
    for k,row in shared.items():
        require(row["from_credit"]==report["actions"][k]["from_credit"],"buyer trajectory tally")
    contrasts={}
    for k in ("dose","recovery"):
        for cap in CAPS:
            label=f"{k}/{cap}"
            credit=entries[f"{k}/credit/{cap}"]
            def differences(b,key):
                return [u[key]-v[key] for u,v in zip(credit,entries[f"{k}/{b}/{cap}"])]
            contrasts[label]={b:differences(b,"pooled_iid") for b in BUYERS if b!="credit"}
    totals={}
    for name,rows in entries.items():
        v=Counter()
        for row in rows:
            v.update({k:n for k,n in row.items() if k!="truth"})
        totals[name]={k:v[k] for k in ("pooled_iid","pooled_smooth","cluster_iid","dense_iid","exact_iid",
                     "local_iid","raw_pooled_iid","protected","surprises","unresolved","complete","missing",
                     "truth_retained","truth_selected")}
    return dict(charges=meter,opportunities=shared,paired_count=len(paired),paired_digest=sha(paired),
                group_digests=[r["digest"] for r in groups],cells=totals,
                credit_minus_alternative_uniform=contrasts,all_subtotals=sha(entries))


if __name__=="__main__":
    print(d.canonical(summarize([group(h) for h in GROUPS])).decode())
