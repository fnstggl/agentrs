"""Read sealed event registers. No sampler, training jobs or deployment compiler."""
from collections import Counter
import base64
import json
import lzma
import os
from pathlib import Path
import sys
for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"
import numpy as np
if __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from execution import Bytecode,build,evaluate,soft_table
from inspection import (BUYERS,KINDS,OLD,ROOT,calibrated,canonical,check_bank,goals,
                        mask,predict,reading,records,require,same,sha,source,table)


HERE=Path(__file__).resolve().parent
REPLAY="91b27e53708980e00d865feb39ad16959196353f9a640d2e78417081e564d213"
NETS=("initial","early","middle","learned","scramble")
AUX=("static","dense","cluster","random","blind","cut","sham","restore")
ARMS=NETS+AUX+("complete","complete_mean")
PERM=[0,7,6,5,4,3,2,1]


def unpack(raw):
    data=lzma.decompress(base64.b64decode(raw.strip(),validate=True))
    item=json.loads(data)
    require(data==canonical(item),"archive encoding")
    return item


def saved_banks():
    raw=(HERE/"retained.xz.b64").read_bytes()
    require(sha(raw)==REPLAY,"retained support commitment")
    return unpack(raw)


def compact(address,rows):
    return dict(address=list(map(int,address)),rows=base64.b64encode(rows.tobytes()).decode())


def read_register(z,normal=False):
    same(sorted(z),["address","rows"],"register layout")
    a=z["address"]
    require(len(a)==193 and all(type(v) is int and 0<=v<=7 for v in a) and a[-1]==0,"state transitions")
    rows=np.frombuffer(base64.b64decode(z["rows"],validate=True),np.uint8).reshape(8,193)
    require(rows.max()<=240 and not rows[:,192].any() and compact(a,rows)==z,"emissions")
    if normal:
        reached=list(dict.fromkeys([0]+a))
        n=len(reached)
        require(reached==list(range(n)) and not rows[n:].any() and
                len(set(r.tobytes() for r in rows[:n]))==n,"canonical states")
    return np.array(a),rows


def build_vm(z):
    if type(z) is list or "field" in z:
        return build(z)
    a,t=read_register(z)
    e=Bytecode()
    slot=e.cell()
    register=e.put("read",slot)
    e.put("write",slot,e.get(e.token,a.tolist()))
    pos=e.put("combine",e.put("affine",register,193,0),e.token)
    return e.finish(e.get(pos,t.ravel().tolist()),True)


def matrix(z):
    # Row i is the increment after token i. A blank denotes reset.
    if type(z) is list:
        require(z==OLD,"non-register physical graph")
        cover=table([mask(z)])[0]
        return np.tile(cover.astype(np.uint8)*240,(193,1))
    if "field" in z:
        t=soft_table(z)
        return np.broadcast_to(t,(193,193))
    address,t=read_register(z)
    return t[address]


def direct(t,words):
    x=np.asarray(words)
    total=t[192,x[:,0]].astype(np.int32)
    total+=t[x[:,:-1],x[:,1:]].sum(1,dtype=np.int32)
    return (total+120)//240


def intervention(plans):
    trained=plans["learned"]
    a,t=read_register(trained,True)
    # A label permutation must act on the next state and the prior row.
    same(plans["cut"],compact([0]*193,t),"state cut")
    same(plans["sham"],compact([PERM[j] for j in a],t[PERM]),"state relabeling")
    sa,st=read_register(plans["sham"])
    restored=compact([PERM[j] for j in sa],st[PERM])
    same([plans["restore"],restored],[trained,trained],"restoration")
    full,cut=map(matrix,(trained,plans["cut"]))
    require(np.array_equal(full,matrix(plans["sham"])) and
            np.array_equal(cut,matrix(plans["static"])) and
            np.array_equal(full[192],cut[192]),"response equivalence")
    return int(np.count_nonzero(full!=cut))


def moments(programs,weights):
    # Independent mask expansion. Preserve floating-point multiplication order
    # for the summary digest recorded by the production code.
    hits=table(map(mask,programs))[:,:192].astype(np.float64)
    p=np.array(weights,dtype=np.float64)
    require(len(p)==len(hits) and p.min()>=0 and p.sum()>0,"mass")
    p=p/p.sum()
    w=p*np.array([z[2] for z in programs])
    return np.matmul(p,hits),np.matmul(hits.T*w,hits)


def dense(base,lag=None):
    origin=np.r_[base,0]
    raw=origin if lag is None else np.vstack([np.column_stack([base-lag,np.zeros(192)]),origin])
    q=np.rint(np.clip(raw,0,1)*240).astype(np.uint8)
    return dict(scale=240,field=base64.b64encode(q.tobytes()).decode())


def partition(base,lag,random):
    centers=np.zeros((8,192))
    if random:
        assignment=np.random.default_rng(460779).integers(0,8,size=192)
    else:
        distances=np.square(lag).sum(1)
        for j in range(1,8):
            centers[j]=lag[distances.argmax()]
            distances=np.minimum(distances,np.square(lag-centers[j]).sum(1))
    for step in range(1,2 if random else 17):
        if not random:
            costs=np.square(centers).sum(axis=1)-np.matmul(2*lag,centers.T)
            assignment=np.argmin(costs,axis=1)
        new=centers.copy()
        for j in set(assignment)-{0}:
            new[j]=np.average(lag[assignment==j],axis=0)
        if np.array_equal(new,centers):
            break
        centers=new
    # Reset is immutable even when the random labels use code zero.
    blocks=np.rint(np.clip(base-centers,0,1)*240).astype(np.uint8)
    ordered={}
    for j in [0,*assignment]:
        ordered.setdefault(blocks[j].tobytes(),len(ordered))
    table8=np.zeros((8,193),dtype=np.uint8)
    for s,i in ordered.items():
        table8[i,:192]=np.frombuffer(s,np.uint8)
    labels=[ordered[blocks[j].tobytes()] for j in assignment]+[0]
    return compact(labels,table8),step


def bindings(logs,h):
    prev=logs[0]["initial"]
    require(prev[0]==prev[1],"paired initial")
    for z,a,b in zip(logs,(0,32,160),(32,160,500),strict=True):
        same((z["h"],z["start"],z["stop"],z["initial"],len(z["log"])),
             (h,a,b,prev,b-a),"checkpoint chain")
        prev=z["digests"]
    return dict(zip(NETS,[logs[0]["initial"][0],logs[0]["digests"][0],
                          logs[1]["digests"][0],*logs[2]["digests"]],strict=True))


def check_state(z,slot,base):
    a,t=read_register(z,True)
    n=int(a.max())+1
    same((slot["classes"],slot["sizes"]),(n,np.bincount(a[:-1],minlength=n).tolist()),"class counts")
    require(1/8-1e-6<=slot["confidence"]<=1+1e-6 and len(bytes.fromhex(slot["proposed"]))==32,
            "slot metadata")
    require(np.array_equal(t[0,:192],np.rint(base*240).astype(np.uint8)),"reset row")
    return n


def diagnostics(meter,bank,mass,base,lag):
    modes={z[2] for z,w in zip(bank,mass) if w>0}
    ratio=float(np.trace(lag)/base.sum())
    if len(modes)==1:
        require(abs(ratio-next(iter(modes)))<1e-12,"mode indicator")
    meter.update(pure_dose=int(modes=={0}),pure_recovery=int(modes=={1}),mixed=int(len(modes)>1))


def verify_fit(f,parent,cap,norm,protected,bank,meter):
    plans=f["plans"]
    info=f["info"]
    same(sorted(plans),sorted(ARMS),"inventory")
    paid=parent["paid"][:int(cap)]
    pilot=parent["fits"][cap]
    require(f["paid"]==pilot["paid"]==sha(paid) and pilot["keep"]==protected,"paid fit")
    meter.update(fits=1,protected=int(protected))
    if protected:
        same((plans,info,f["wrong"]),({k:OLD for k in ARMS},{"protected":True},{}),"safeguard")
        return
    require(not info["protected"],"safeguard")
    programs,mass,stats=bank
    check_bank(norm,programs,mass,stats,False)
    for k,v in stats.items():
        if k!="predictions":
            same(v,pilot["solver"][k],"pilot particle counters")
    same(programs[pilot["solver"]["selected"]],pilot["raw"]["pooled"],"pilot medoid")
    base,lag=moments(programs,mass)
    same((sha(programs),sha(mass),stats,sha(base.tobytes()+lag.tobytes())),
         (info["programs"],info["mass"],info["work"],info["summary"]),"belief")
    diagnostics(meter,programs,mass,base,lag)
    same((plans["static"],plans["dense"]),(dense(base),dense(base,lag)),"first and second moments")
    for k in ("random","cluster"):
        same((plans[k],info[k]),partition(base,lag,k=="random"),"classical")
    labels={k:base for k in (*NETS,"blind")}
    ex=parent["exact"]["fits"][cap]["stats"]
    if ex["complete"]:
        labels["complete"],g=moments(ex["witnesses"],ex["weights"])
        same(plans["complete_mean"],dense(labels["complete"],g),"complete distribution")
        meter["complete"]+=1
    else:
        same((plans["complete"],plans["complete_mean"]),(None,None),"censored search")
    same(sorted(info["slots"]),sorted(labels),"neural plans")
    for k,b in labels.items():
        n=check_state(plans[k],info["slots"][k],b)
        if k=="learned":
            meter[f"classes_{n}"]+=1
    changed=intervention(plans)
    meter.update(edited=int(changed!=0),changed_pairs=changed,
                 sham_noop=int(plans["sham"]==plans["learned"]),
                 blind_same=int(np.array_equal(matrix(plans["blind"]),matrix(plans["learned"]))))
    q,y=zip(*norm)
    expected={k:int(np.count_nonzero(direct(matrix(z),q)!=y)) for k,z in plans.items() if z is not None}
    same(f["wrong"],expected,"paid discrepancies")


def grade(z,words,target,head,memo):
    if z is None:
        return dict(hash=None,head=head,missing=True,iid=[0,24576],smooth=[0,24576])
    key=sha(z)
    if key not in memo:
        code=build_vm(z)
        result,n,c=evaluate(code,words)
        require(np.array_equal(direct(matrix(z),words),result),"D01 direct mismatch")
        memo[key]=(sha(code),len(code),n,c,result)
    digest,size,n,c,result=memo[key]
    y=64-result if head else result
    grades=dict(head=head,hash=digest,size=size,nodes=n,cells=c,pred=sha(y.astype(np.uint8).tobytes()))
    for label,error in zip(("iid","smooth"),np.split(abs(y-target),2)):
        grades[label]=[int((error==0).sum()),int(error.sum())]
    return grades


def tally(meter,actual,suffix):
    for arm in ("learned","static","dense","blind","cluster","random","scramble","initial","cut"):
        for task in ("iid","smooth"):
            meter[arm+"_"+task]+=actual[arm+suffix][task][0]
    for task in ("iid","smooth"):
        delta=actual["learned"+suffix][task][0]-actual["cut"+suffix][task][0]
        meter[task+("_help" if delta>0 else "_harm" if delta<0 else "_tie")]+=1


def compare(r,pilot,weights,banks,used,summary,charges,queries,cache):
    h,k=pilot["group"],pilot["kind"]
    ref,flip=source(h,k)
    target=np.asarray([reading(ref,q) for q in queries])
    if flip:
        target=64-target
    goal_hash=sha(list(zip(queries.tolist(),target.tolist())))
    same((r["group"],r["kind"],r["weights"],r["goals"],sorted(r["paths"])),
         (h,k,weights,goal_hash,sorted(BUYERS)),"live unit")
    same((pilot["head"],pilot["goals"],pilot["ref"]),(flip,goal_hash,ref),"source and goals")
    compiled={"16":set(),"32":set()}
    for b,d in r["paths"].items():
        parent=pilot["paths"][b]
        require(d["seal"]==sha(d["fits"]["16"]),"sealed early graph")
        same((sorted(d["fits"]),sorted(d["scores"])),(["16","32"],["16","32"]),"caps")
        expected={}
        for cap,suffix in (("16",""),("32","32")):
            src=parent["paid"][:int(cap)]
            require(len(src)==int(cap) and src[0]==[[192]*32,64*flip],"calibration")
            norm,head,old=calibrated(src)
            require(head==flip and all(reading(ref,w)==y for w,y in norm),"paid responses")
            f=d["fits"][cap]
            meter=summary[k+"/"+cap]
            key=sha(norm)
            if not old:
                used.add(key)
            verify_fit(f,parent,cap,norm,old,None if old else banks[key],meter)
            hashes={}
            for name,z in f["plans"].items():
                entry=grade(z,queries,target,head,cache)
                hashes[name]=entry["hash"]
                expected[name+suffix]=entry
            same(hashes,f["hashes"],"all exports")
            require(hashes["learned"]==hashes["restore"],"byte restoration")
            same(expected,d["scores"][cap],"deployed grades")
            tally(meter,expected,suffix)
            for cell in expected.values():
                charges["axes"]+=1
                if cell["hash"] is None:
                    charges["missing"]+=1
                else:
                    compiled[cap].add(cell["hash"])
    for cap,count in (("16",45),("32",90)):
        j=r["judge"][cap]
        n=len(compiled[cap])
        same((j["programs"],j["frames"],j["fits"]),(n,n*1024*48,count),"execution bill")
        charges.update(programs=n,frames=n*1024*48)


def indistinguishable(pilot,words):
    d=pilot["paths"]["active"]
    s=d["exact"]["fits"]["16"]["stats"]
    require((pilot["group"],pilot["kind"],s["complete"],s["count"])==(0,"recovery",True,20),
            "witness prefix")
    bank=s["witnesses"]
    q,y=zip(*d["paid"][:16])
    require((predict(bank,q)==y).all() and all(g[2]==1 for g in bank),"support")
    left=[0,13,11,4]
    right=[10,3,1,14]
    offset=np.zeros(len(bank),dtype=np.int64)
    offset[left]=1
    offset[right]=-1
    x=table(map(mask,bank))[:,:192].astype(np.int64)
    require(offset.sum()==0 and not (offset@x).any() and not (x.T@(offset[:,None]*x)).any(),
            "different moments")
    query=[8,0,52,0,133,0]*8
    values=predict(bank,[query])[:,0]
    same((values[left].tolist(),values[right].tolist()),([8,24,8,8],[16,16,0,16]),"example")
    prior=np.array(s["weights"])
    shifted=prior+offset
    require(shifted.min()>0 and prior.sum()==60,"full support")
    features=[moments(bank,weights) for weights in (prior,shifted)]
    require(all(np.array_equal(x.astype("f"),y.astype("f")) for x,y in zip(*features)),
            "float32 input changed")
    counts=predict(bank,[words[306]])[:,0]
    freq=[[int(w[counts==j].sum()) for j in range(9,13)] for w in (prior,shifted)]
    same(freq,[[12,22,20,6],[13,20,21,6]],"goal 306")
    return dict(paid=sha(d["paid"][:16]),add=left,subtract=right,example=values[left+right].tolist(),
                iid_index=306,counts=[9,10,11,12],goal=sha(words[306].tolist()),frequencies=freq)


def audit():
    pilots=records()
    banks=saved_banks()
    used=set()
    charges=Counter()
    metrics={k+"/"+n:Counter() for k in KINDS for n in ("16","32")}
    digests=[]
    for h in range(8):
        raw=(ROOT/f"compiled-{h}.xz.b64").read_bytes()
        digests.append(sha(raw))
        logs,rows=unpack(raw)
        weights=bindings(logs,h)
        q=np.array(goals(h))
        memo={}
        for i,(pilot,row) in enumerate(zip(pilots[4*h:4*h+4],rows,strict=True)):
            compare(row,pilot,weights,banks,used,metrics,charges,q,memo)
            if h==0 and i==1:
                witness=indistinguishable(pilot,q)
        charges["distinct_group_artifacts"]+=len(memo)
    same(sorted(used),sorted(banks),"bank coverage")
    manifest="".join(f"{v}  strata/compiled-{h}.xz.b64\n" for h,v in enumerate(digests))
    require(manifest==(ROOT/"compiled.sha256").read_text(),"archive digests")
    return dict(archives=digests,retained=REPLAY,bank_count=len(banks),charges=charges,
                cells=metrics,collision=witness)


if __name__=="__main__":
    print(canonical(audit()).decode())
