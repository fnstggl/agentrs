"""Independent transfer receipt audit. No acquisition, training or edits run here."""
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from random import Random
import json
import os
import sys
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
import torch
torch.set_num_threads(1)
from lab.credit_map import init,predict
from lab.graph import Program
from lab.integer_batch import run as execute

CONFIG=dict(gaussian=None,untrained=("live",0),after100=("live",5),after1000=("live",50),
            live=("live",500),shuffled=("shuffled",500),single=("single",500))
LAWS=("keep","invert","plain","select","store")
TRIPLES=list(permutations(range(12),3))
PLAIN=[(i,(i+1)%12,(i+2)%12) for i in range(12)]
DIC=[("plain",*q) for q in PLAIN]+[(k,*q) for k in ("select","store") for q in TRIPLES]
A,B,C=np.array(TRIPLES).T
FILES=["aggregate/"+f+".py" for f in ("plant","transfer","pilot","train")]+[
    "lab/"+f+".py" for f in ("credit_map","reassign","mixture","indicator","integer_batch","graph")]


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def encode(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def digest(x):
    return sha256(x if isinstance(x,bytes) else encode(x)).hexdigest()


def same(x,y,msg):
    check(encode(x)==encode(y),msg)


def read(path):
    return json.loads(path.read_bytes())


def words(seed):
    rng=Random(seed)
    return [tuple(rng.randrange(4096) for _ in range(8)) for _ in range(256)]


def system(group,law):
    rng=Random(807121+group)
    hidden=rng.sample(TRIPLES,8)
    invert=rng.randrange(2)
    if law in ("keep","invert"):
        return "plain",PLAIN[:8],int(law=="invert")
    return law,hidden,invert


def source(spec,w):
    law,parts,flip=spec
    total=0
    for a,b,c in parts:
        if law=="store":
            value=0
            for x in w:
                if x>>b&1:
                    value=x>>a&1
            total+=value&(w[-1]>>c)
        else:
            i=a if law=="plain" or w[-1]>>b&1 else c
            total+=w[-1]>>i&1
    return 8-total if flip else total


def design(ws):
    # Forward propagation of all possible indicator values from reset.
    persistent=np.zeros((len(ws),1320),np.uint8)
    for u in np.array(ws,np.uint16).T:
        switches=(u[:,None]>>np.arange(12,dtype=np.uint16))&1
        persistent=np.where(switches[:,B],switches[:,A],persistent)
    flags=switches
    gate=np.where(flags[:,B],flags[:,A],flags[:,C])
    return np.column_stack((flags,gate,persistent&flags[:,C])).astype(float)


def parts(x):
    f=(8*(1320-8)/(1320-1))**.5
    for group in (x[:,:12],x[:,12:1332],x[:,1332:]):
        q=np.ascontiguousarray(group)
        mu=q.mean(1)
        yield 8*mu,(q-mu[:,None])*(f/(group.shape[1]**.5))


def gauss(ws,y,x,test):
    observed={}
    dynamic=any(observed.setdefault(q[-1],b)!=b for q,b in zip(ws,y,strict=True))
    result=[]
    logits=[]
    for k,((m,z),(m2,z2)) in enumerate(zip(parts(x),parts(test),strict=True)):
        G=z@z.T+.05*np.eye(len(y))
        b=y-m
        a=np.linalg.inv(G)@b
        logits.append(-.5*(b@a+np.linalg.slogdet(G)[1]) if k==2 or not dynamic else -np.inf)
        result.append(m2+(z2@z.T)@a)
    p=np.exp(logits-np.max(logits))
    return sum(w*v for w,v in zip(p/p.sum(),result,strict=True))


@torch.no_grad()
def response(model,paid,y,x,query,test):
    if model is None:
        return gauss(paid,y,x,test)
    return predict(model,paid,y[None],query)[0].numpy().astype(float)


def modelbank(path):
    src={name:digest(Path(name).read_bytes()) for name in FILES}
    result={}
    for name,location in CONFIG.items():
        receipt=read(path/"transfer"/(name+".key"))
        same(receipt["files"],src,"source hash")
        code=None
        result[name]=None
        if location:
            mode,step=location
            net=init(mode)
            net.load_state_dict(torch.load(path/mode/f"{step}.pt",weights_only=True,map_location="cpu"))
            result[name]=net.eval()
            code=digest(b"".join(p.detach().numpy().astype("<f4").tobytes() for p in net.parameters()))
            if step:
                same(read(path/mode/"run.json")[step-1]["key"],code,"snapshot")
        same(code,receipt["net"],name+" key")
    return result


@lru_cache(maxsize=12)
def sensor(channel):
    return tuple((word>>channel)&1 for word in range(4096))


@lru_cache(maxsize=96)
def export(indices):
    # Rebuild the serialized D01 DAG without calling its production emitter.
    nodes=[]
    shared={}
    def op(*v):
        if v in shared:return shared[v]
        i=len(nodes)
        nodes.append(v)
        if v[0]!="write":
            shared[v]=i
        return i
    inp=op("input")
    def flag(i):
        return op("gather",inp,sensor(i))
    z=op("constant",0)
    one=op("constant",1)
    store=0
    out=z
    for i,j in enumerate(indices):
        law,a,b,c=DIC[j]
        source=flag(a)
        if law=="select":
            source=op("select",op("compare",flag(b),one),source,flag(c))
        if law=="store":
            new=op("select",op("compare",flag(b),one),source,op("read",store))
            op("write",store,new)
            source=op("select",op("compare",flag(c),one),new,z)
            store+=1
        out=op("combine",out,op("affine",source,2**i,0))
    raw=encode(dict(nodes=nodes,out=out,initial=[0]*store))
    vm=Program.load(raw.decode())
    check(vm.dump().encode()==raw,"VM reload")
    return digest(raw),len(raw),vm


def traces(vm,ws,idx):
    values=np.array(ws)
    got=execute(vm,values)
    # Every emitted packed bit and every time step, including intermediate calls.
    k,a,b,c=zip(*(DIC[j] for j in idx))
    active=(np.array(k)=="store")
    select=(np.array(k)=="select")
    state=np.zeros((len(ws),len(idx)),int)
    for t,u in enumerate(values.T):
        x,gate,enable=[(u[:,None]>>v)&1 for v in (a,b,c)]
        state=np.where(gate,x,state)
        terms=np.where(active,state&enable,np.where(select&~gate.astype(bool),enable,x))
        check(np.array_equal(terms@(1<<np.arange(len(idx))),got[:,t]),"packed emission")
    return terms.astype(float)


def count(raw):
    return np.floor(np.round(np.clip(raw,0,8),10)+.5).astype(int)


def marks(pred,true):
    return dict(hits=int((pred==true).sum()),absolute=int(np.abs(pred-true).sum()),
                predictions="".join(map(str,pred)))


def optimum(x,y):
    # Solve full KKT equations. The prior's linear term is constant
    # on the feasible plane, since its coefficients are all equal.
    k=x.shape[1]
    M=np.ones((k+1,k+1))
    M[:-1,:-1]=x.T@x+np.eye(k)
    M[-1,-1]=0
    return np.linalg.solve(M,np.r_[x.T@y,8])[:-1]


def score(record,x,y,q,truth,flip):
    w=optimum(x,y)
    check(abs(w.sum()-8)<1e-9 and np.allclose(w,record["head"],rtol=0,atol=3e-10),"fresh head")
    values=count(q@w)
    pred=8-values if flip else values
    expected=marks(pred,truth)
    expected.update(flip=flip,measured=int((count(x@w)==y).sum()))
    same(expected,{k:v for k,v in record.items() if k!="head"},"grade")
    return pred


def forecast(record,z,truth,flip):
    v=8-z if flip else z
    result=marks(8-count(8-v) if flip else count(v),truth)
    mse=float(((v-truth)**2).mean())
    same(result,{k:b for k,b in record.items() if k!="mse"},"forecast diagnostics")
    check(abs(record["mse"]-mse)<1e-12,"forecast error")
    return result["hits"],mse


def refit_alternatives(common,x,y,proxy,target):
    # Solve every bordered least-squares problem from scratch in small batches.
    terms=np.arange(x.shape[1])
    terms=terms[np.isin(terms,common,invert=True)]
    costs=np.full(x.shape[1],np.inf)
    k=len(common)+1
    for start in range(0,len(terms),128):
        ids=terms[start:start+128]
        picks=np.column_stack((np.tile(common,(len(ids),1)),ids))
        X=x.T[picks]
        H=np.ones((len(ids),k+1,k+1))
        H[:,:k,:k]=X@X.transpose(0,2,1)+np.eye(k)
        H[:,-1,-1]=0
        b=np.column_stack((X@y,np.full(len(ids),8.)))
        fit=np.linalg.solve(H,b[:,:,None])[:,:k,0]
        projection=fit[:,:-1]@proxy[:,common].T+fit[:,[-1]]*proxy.T[ids]
        costs[ids]=((projection-target)**2).sum(1)
    return costs


def all_costs(inc,x,y,p,pt,diag,dots):
    # Border the equality-constrained KKT matrix by one unknown.
    k=len(inc)
    X=x[:,inc]
    H=np.ones((k+1,k+1))
    H[:k,:k]=X.T@X+np.eye(k)
    H[k,k]=0.
    rhs=np.r_[X.T@y,8]
    b=np.vstack((X.T@x,np.ones(x.shape[1])))
    inv=np.linalg.inv(H)
    w=inv@rhs
    R=inv@b
    s=(dots-b.T@w)/(1.+x.sum(0)-(b*R).sum(0))
    v=w[:-1,None]-s*R[:-1]
    # Squared error via proxy Gram entries. The target norm cancels.
    sub=p[inc]
    col=pt[inc]
    value=(v*(sub[:,inc]@v + 2*(s*sub-col[:,None]))).sum(0)+s*(s*diag-2*pt)
    value[inc]=np.inf
    return value


def audit_edits(log,x,y,g,p,target,bill,direct):
    ids=list(range(12))
    pt=g.T@target
    diag=np.diag(p)
    dots=x.T@y
    check(len(log)==20,"edit count")
    baseline=float(np.square(g[:,ids]@optimum(x[:,ids],y)-target).sum())
    changes=0
    for j,(old,new,gain) in enumerate(log):
        pos=j-4
        prev=None if j<4 else ids[pos]
        check(old==prev and 0<=new<len(DIC),"replacement position")
        base=ids if j<4 else ids[:pos]+ids[pos+1:]
        check(new not in base,"duplicated feature")
        scores=all_costs(base,x,y,p,pt,diag,dots)
        bill["refit_candidates"]+=len(scores)-len(base)
        bill["proposals"]+=len(scores)-len(base)-int(old is not None)
        bill["decisions"]+=1
        if direct:
            fresh=refit_alternatives(base,x,y,g,target)
            check(np.allclose(fresh,scores+target@target,atol=3e-8,rtol=0),"direct all-candidate SSE")
            bill["direct_decisions"]+=1
            bill["direct_candidates"]+=int(np.isfinite(fresh).sum())
        delta=scores[new]-scores.min()
        check(delta<=1.1e-9,"candidate inferior")
        bill["near_ties"]+=int((abs(scores-scores.min())<=1.1e-9).sum()>1)
        bill["numeric_order"]+=int(int(scores.argmin())!=new)
        if j<4:
            ids.append(new)
            bill["forced_negative"]+=int(gain<0)
        else:
            if new!=old:
                check(gain>1e-9,"missing incumbent preference")
                changes+=1
            ids[pos]=new
        updated=float(np.square(g[:,ids]@optimum(x[:,ids],y)-target).sum())
        check(abs(baseline-updated-gain)<2e-8,"fresh marginal gain")
        baseline=updated
    bill["replacements"]+=changes
    return tuple(ids)


def facts(path,g,k):
    item=read(path/"obs"/f"{g}-{k}-integrated.json")[0]
    rows=item["rows"]
    check(len(rows)==32 and item["observations"]==32 and item["presses"]==128,"tape length")
    same(rows[0][0],[0]*4,"zero opener")
    same(rows[1][0],[4095]*4,"one opener")
    check(all(type(v) is int and 0<=v<=8 and len(w)==4 and
              all(type(x) is int and 0<=x<4096 for x in w) for w,v in rows),"paid record")
    for i,((w,v),log) in enumerate(zip(rows,item["actions"],strict=True)):
        same(digest([rows[:i],w,log["pred"]]),log["pre"],"paid prefix")
    return rows


def audit_case(path,models,proxy,g,p,group,law,bill):
    rows=facts(path,group,law)
    true=system(group,law)
    check(all(source(true,w)==v for w,v in rows),"paid replies")
    paid=tuple(tuple(q) for q,v in rows)
    flip=true[-1]
    y=np.array([8-v if flip else v for q,v in rows],float)
    x=design(paid)
    goals=words(817121+group)
    actual=np.array([source(true,q) for q in goals])
    future=design(goals)
    check(set(proxy).isdisjoint(goals),"proxy overlap")
    check(len(set(goals))==len(goals),"goal reuse")
    checks={}
    receipts={}
    for m,model in models.items():
        raw=path/"transfer"/f"{group}-{law}-{m}.json"
        record,cost=read(raw)
        check(set(cost)=={"early","late","judge","peak_kib","wall"} and min(cost.values())>=0,"cost")
        same(set_keys(record),["16","32","paid"],"both caps")
        same(digest(rows),record["paid"],"wrong paid tape")
        checks[m]={}
        receipts[m]=digest(record)
        for cap in (16,32):
            source_rows=paid[:cap]
            cut=y[:cap]
            basis=x[:cap]
            rec=record[str(cap)]
            proxy_value=response(model,source_rows,cut,basis,proxy,g)
            same(digest(proxy_value.astype("<f8").tobytes()),rec["proxy"],"proxy forecast "+m)
            sample=group==0 and law in ("store","select")
            ids=audit_edits(rec["edits"],basis,cut,g,p,proxy_value,bill,sample)
            same([DIC[j] for j in ids],rec["terms"],"program terms")
            h,n,vm=export(ids)
            same((h,n),(rec["raw"],rec["size"]),"program bytes")
            observed=traces(vm,paid,ids)
            unseen=traces(vm,goals,ids)
            check(np.array_equal(observed,x[:,ids]) and np.array_equal(unseen,future[:,ids]),"terminal columns")
            expected=response(model,source_rows,cut,basis,goals,future)
            hits,mse=forecast(rec["forecast"],expected,actual,flip)
            same(set_keys(rec["score"]),(["16","32"] if cap==16 else ["32"]),"grade coverage")
            changes=sum(r!=v for r,v,gain in rec["edits"][4:])
            for opened in (16,32) if cap==16 else (32,):
                slot="frozen" if opened!=cap else str(cap)
                saved=rec["score"][str(opened)]
                predicted=score(saved,observed[:opened],y[:opened],unseen,actual,flip)
                checks[m][slot]=dict(hits=int((predicted==actual).sum()),correct=(predicted==actual),
                    pred=predicted,forecast=hits,mse=mse,ids=ids,proxy=rec["proxy"],edits=changes,
                    measured=saved["measured"],absolute=saved["absolute"])
                bill["grades"]+=1
            bill["locks"]+=1
            bill["trace_steps"]+=len(paid)*4+len(goals)*8
    return checks,receipts


def set_keys(q):
    return sorted(q)


def differences(a,b):
    changed=a["pred"]!=b["pred"]
    return dict(changed_program=int(a["ids"]!=b["ids"]),
                same_set=int(set(a["ids"])==set(b["ids"])),
                changed_proxy=int(a["proxy"]!=b["proxy"]),
                new_terms=len(set(a["ids"])-set(b["ids"])),
                changed_predictions=int(changed.sum()),
                recovered=int((a["correct"]&~b["correct"]).sum()),
                lost=int((b["correct"]&~a["correct"]).sum()),
                wins=int(a["hits"]>b["hits"]),lower=int(a["hits"]<b["hits"]),
                hit_delta=a["hits"]-b["hits"])


def summarize(root,stream):
    # Join the semantic receipts to the recorded edit traces for direct
    # comparisons. No subsequent hypothesis selection uses these outcomes.
    bill=Counter()
    details=[]
    totals=defaultdict(Counter)
    pairs=defaultdict(Counter)
    order=[(g,k) for g in range(16) for k in LAWS]
    for ((g,law),(results,receipts,stats)) in zip(order,stream,strict=True):
        details.append((g,law,receipts))
        bill.update(stats)
        records={m:read(root/"transfer"/f"{g}-{law}-{m}.json")[0] for m in CONFIG}
        check(all(digest(records[m])==receipts[m] for m in CONFIG),"changed record")
        for name,values in results.items():
            for key,r in values.items():
                a=totals[f"{law}/{name}/{key}"]
                a.update(hits=r["hits"],absolute=r["absolute"],measured=r["measured"])
                if key!="frozen":
                    a.update(forecast=r["forecast"],mse=r["mse"]/16,exchanges=r["edits"])
                    a.update([DIC[j][0] for j in r["ids"]])
        if law=="keep":
            clean=results
        if law=="invert":
            for name in CONFIG:
                for stage,v in results[name].items():
                    other=clean[name][stage]
                    check(v["proxy"]==other["proxy"] and v["ids"]==other["ids"] and
                          (8-v["pred"]==other["pred"]).all(),"recoding parity")
                    bill["recoded_pairs"]+=1
        for stage in ("16","32","frozen"):
            for rival in ("gaussian","shuffled","single","untrained"):
                mark=pairs[f"{law}/{stage}/live-minus-{rival}"]
                mark.update(differences(results["live"][stage],results[rival][stage]))
                if stage!="frozen":
                    a,b=(records[name][stage]["edits"] for name in ("live",rival))
                    pivot=next((i for i,(u,v) in enumerate(zip(a,b)) if u[:2]!=v[:2]),len(a))
                    mark.update(common_prefix=pivot,divergent=int(pivot<20))
                    if pivot<20:
                        check(a[pivot][0]==b[pivot][0],"departure before matched candidate set")
            if stage=="32":
                for name in ("live","gaussian"):
                    values=results[name]
                    pairs[f"{law}/late/{name}-rebuilt-minus-frozen"].update(differences(values["32"],values["frozen"]))
    for v in totals.values():
        if "mse" in v:v["mse"]=round(v["mse"],10)
    return dict(checks=bill,case_records=digest(details),totals=dict(totals),comparisons=dict(pairs))


def audit(root):
    models=modelbank(root)
    expected={f"{g}-{k}-{name}.json" for name in models for g in range(16) for k in LAWS}
    check({p.name for p in (root/"transfer").glob("*.json")}==expected,"panel coverage")
    proxy=words(847121)
    grid=design(proxy)
    gram=grid.T@grid
    def stream():
        for group in range(16):
            for law in LAWS:
                b=Counter()
                cases,receipts=audit_case(root,models,proxy,grid,gram,group,law,b)
                yield cases,receipts,b
    return summarize(root,stream())


if __name__=="__main__":
    print(encode(audit(Path(sys.argv[1]))).decode())
