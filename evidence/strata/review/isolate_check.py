"""Regrade the exposed event-register ablations. Optional independent neural queries."""
from collections import Counter
from pathlib import Path
import sys
import json
if __package__:
    from . import deployed as d
else:
    import deployed as d
import numpy as np

BASE=("learned","cut","sham","restore","static","cluster","dense")
TEST=("refit","threshold","diagonal","factor","padded","doubled","permuted")
ALL=BASE+TEST
REPORT=("learned","refit","threshold","cluster","dense","diagonal","factor","padded")


def freeze(assignment,values):
    rows=np.rint(240*np.clip(values,0,1)).astype(np.uint8)
    ordered=[rows[0].tobytes()]
    ids=[]
    for j in assignment:
        key=rows[j].tobytes()
        if key not in ordered:
            ordered.append(key)
        ids.append(ordered.index(key))
    t=np.zeros((8,193),np.uint8)
    for j,key in enumerate(ordered):
        t[j,:192]=np.frombuffer(key,np.uint8)
    return d.compact(ids+[0],t)


def projection(labels,mu,lag):
    # Every nonreset class has an independent optimum per column.
    a=np.asarray(labels)[:192]
    y=np.tile(mu,(8,1))
    for code in set(a)-{0}:
        y[code]=mu-np.average(lag[a==code],axis=0)
    return freeze(a,y)


def canonical_partition(z):
    seen={0:0}
    return tuple(seen.setdefault(j,len(seen)) for j in z["address"])


def compare(a,b):
    gap=abs(d.matrix(a).astype(np.int32)-d.matrix(b))
    return dict(changed=int(gap.any()),entries=int(np.count_nonzero(gap)),ticks=int(gap.sum()),
                partition=int(canonical_partition(a)!=canonical_partition(b)))


def forward(state,mu,lag,ids):
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        x=torch.FloatTensor(mu)
        pair=torch.FloatTensor(lag)
        avg=pair.mean(-1)
        inputs=torch.stack([x,pair.diag(),x*(1-x),avg,pair.square().mean(-1),avg.mean().expand_as(avg)],1)
        def affine(name,v):
            return F.linear(v,state[name+".weight"],state[name+".bias"])
        z=torch.tanh(affine("seed.2",F.silu(affine("seed.0",inputs))))
        cell=torch.nn.GRUCell(16,24)
        cell.load_state_dict({k:state["step."+k] for k in cell.state_dict()})
        for _ in range(2):
            msg=affine("send",z)
            a=(pair@msg)/len(x)
            z=cell(torch.cat([a,a-avg[:,None]*msg.mean(0)],1),z)
        labels=affine("place",z).softmax(1).argmax(1).numpy()[ids]
        emissions=(x[:,None]*torch.sigmoid(affine("read",z))).T.numpy()
        return freeze(labels,np.vstack([mu,emissions])[:,ids])


def probes(state,mu,lag,mass):
    indices=np.arange(192)
    r=lag.diagonal()
    factor=np.outer(r,r)/mass if mass else np.zeros_like(lag)
    np.fill_diagonal(factor,r)
    p=np.random.default_rng(970241).permutation(192)
    inv=np.argsort(p)
    return dict(learned=forward(state,mu,lag,indices),
                diagonal=forward(state,mu,np.diag(r),indices),
                factor=forward(state,mu,factor,indices),
                padded=forward(state,np.r_[mu,np.zeros(192)],np.pad(lag,((0,192),(0,192))),indices),
                doubled=forward(state,np.r_[mu,mu],np.tile(lag,(2,2)),indices),
                permuted=forward(state,mu[p],lag[np.ix_(p,p)],inv))


def weights(h,root,record):
    if root is None:
        return None
    import torch
    if __package__:
        from .deployed_forward import fingerprint
    else:
        from deployed_forward import fingerprint
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    w=torch.load(root/f"compiler-{h}-500.pt",map_location="cpu",weights_only=True)[0][0]
    d.require(fingerprint(w)==record["digests"][0],"learned checkpoint")
    return w


def replay(f,prior,rows,bank,state,impact):
    d.same(sorted(f["plans"]),sorted(ALL),"plan coverage")
    z=f["plans"]
    norm,head,protected=d.calibrated(rows)
    d.require(d.sha(rows)==f["paid"]==prior["paid"] and prior["info"]["protected"]==protected,"ledger")
    for name in BASE:
        d.same((z[name],f["hashes"][name]),(prior["plans"][name],prior["hashes"][name]),"frozen comparator")
    if protected:
        d.same((f["info"],z),({},dict.fromkeys(ALL,d.OLD)),"original safeguard")
        return
    g,w,_=bank[d.sha(norm)]
    mu,lag=d.moments(g,w)
    d.require(d.sha(mu.tobytes()+lag.tobytes())==prior["info"]["summary"],"moments")
    m=sum(v for a,v in zip(g,w) if a[2])/sum(w)
    for name in TEST:
        d.read_register(z[name],True)
    d.same(z["refit"],projection(z["learned"]["address"],mu,lag),"fixed partition")
    d.same(z["threshold"],projection((lag.diagonal()>.5).astype(int),mu,lag),"threshold")
    if state is not None:
        for name,v in probes(state,mu,lag,m).items():
            d.same(z[name],v,"neural view "+name)
    for name in ("doubled","permuted"):
        d.same(z[name],z["learned"],"observed symmetry")
    diff={k:compare(z["learned"],z[k]) for k in TEST}
    d.same(f["info"],dict(density=float(mu.mean()),mass=m,support=len(w),diff=diff),"diagnostics")
    target=mu-lag
    # Uniform average over all ordered pairs of nonblank sites.
    losses={k:float(np.mean((d.matrix(z[k])[:192,:192]/240.-target)**2)) for k in REPORT}
    d.require(losses["refit"]<=losses["learned"]+1e-15 and
              all(v>=losses["dense"]-1e-15 for v in losses.values()),"projection bound")
    impact.update({k+"_mse":v for k,v in losses.items()})
    impact.update(refit_merged=diff["refit"]["partition"],single=int(len(g)==1))
    for name in TEST:
        impact.update({name+"_"+k:v for k,v in diff[name].items()})


def one_case(pilot,compiled,record,banks,state,words,cache,bill,totals,reported):
    h,k=pilot["group"],pilot["kind"]
    for r in (compiled,record):
        d.same((r["group"],r["kind"],sorted(r["paths"])),(h,k,sorted(d.BUYERS)),"case")
    reference,flip=d.source(h,k)
    y=np.asarray([d.reading(reference,q) for q in words])
    if flip:
        y=64-y
    digests={"16":set(),"32":set()}
    for b,v in record["paths"].items():
        source=compiled["paths"][b]
        paid=pilot["paths"][b]["paid"]
        frozen={}
        for cap,suffix in (("16",""),("32","32")):
            rows=paid[:int(cap)]
            d.require(rows[0]==[[192]*32,64*flip],"head")
            meter=totals[k+"/"+cap]
            f=v["fits"][cap]
            replay(f,source["fits"][cap],rows,banks,state,meter)
            result={a:d.grade(z,words,y,flip,cache) for a,z in f["plans"].items()}
            d.same(f["hashes"],{a:z["hash"] for a,z in result.items()},"program bytes")
            d.same({a:result[a] for a in BASE},{a:source["scores"][cap][a+suffix] for a in BASE},"old grade")
            frozen.update({a+suffix:z for a,z in result.items()})
            d.same(v["scores"][cap],frozen,"all scores")
            digests[cap].update(x["hash"] for x in frozen.values())
            bill["fits"]+=len(frozen)
            meter["fits"]+=1
            location=reported.setdefault("/".join([k,b,cap]),{name:Counter() for name in ALL})
            for name,entry in result.items():
                location[name].update(iid=entry["iid"][0],abs=entry["iid"][1],smooth=entry["smooth"][0],
                         paths=1,effect=int(entry["pred"]!=result["learned"]["pred"]))
                if name in TEST and f["info"]:
                    location[name].update(f["info"]["diff"][name])
            for tag in ("iid","smooth"):
                for name in REPORT:
                    meter[name+"_"+tag]+=result[name][tag][0]
            if k=="recovery" and all(len(set(f["plans"][u]["address"]))==2
                                     for u in ("learned","refit","threshold")):
                meter["matched_two"]+=1
                for tag in ("iid","smooth"):
                    for arm in ("learned","refit","threshold"):
                        meter["two_"+arm+"_"+tag]+=result[arm][tag][0]
            for name in TEST:
                meter[name+"_effect"]+=int(result[name]["pred"]!=result["learned"]["pred"])
    for cap,n in (("16",42),("32",84)):
        cost=record["costs"][cap]
        count=len(digests[cap])
        d.same((cost["fits"],cost["programs"],cost["frames"]),(n,count,49152*count),"execution cost")
        bill.update(programs=count,frames=49152*count)


def audit(root=None):
    banks=d.saved_banks()
    pilots=d.records()
    totals={k+"/"+cap:Counter() for k in d.KINDS for cap in ("16","32")}
    bill=Counter()
    manifest=[]
    reported={}
    for h in range(8):
        logs,compiled=d.unpack((d.ROOT/f"compiled-{h}.xz.b64").read_bytes())
        net=weights(h,root,logs[-1])
        path=d.ROOT/f"ablate-{h}.xz.b64"
        blob=path.read_bytes()
        manifest.append(f"{d.sha(blob)}  {path}\n")
        words=np.asarray(d.goals(h))
        cache={}
        for p,a,r in zip(pilots[4*h:4*h+4],compiled,d.unpack(blob),strict=True):
            d.same(a["weights"],d.bindings(logs,h),"model links")
            one_case(p,a,r,banks,net,words,cache,bill,totals,reported)
        bill["unique_group_plans"]+=len(cache)
    d.require(d.sha("".join(manifest).encode())=="573f674685f93760ac1a14ea160a20aee3e3cc1c602483b23641cf20281806e8",
              "archive digests")
    summary=json.loads((d.ROOT/"isolation.json").read_bytes())
    d.same(reported,summary["cells"],"published contrasts")
    for k in ("programs","fits","frames"):
        d.require(bill[k]==summary["cost"]["judge_"+k],"published bill")
    for cell in totals.values():
        for field in list(cell):
            if field.endswith("_mse"):
                cell[field]=round(cell[field]/cell["fits"],14)
    return dict(charges=bill,cells=totals)


if __name__=="__main__":
    print(d.canonical(audit(Path(sys.argv[1]) if sys.argv[1:] else None)).decode())
