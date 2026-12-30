"""Independent evaluation of the covariance, paired decisions, and frozen grades."""
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
from random import Random
import sys

from aggregate.review import selection as old
from lab import anticipate as observed
import numpy as np

same,check,digest,read=old.same,old.check,old.digest,old.read
MODELS=("live","gaussian","shuffled")
POLICIES=("current","mean","full")
LOOKUP={v:i for i,v in enumerate(old.DIC)}
LOCATIONS=[(i,i+8) for i in range(8)]+[(i,i+1) for i in range(0,16,2)]


def imaginary():
    r=Random(873012)
    result=[]
    for i in range(16):
        w=[r.randint(0,4095) for _ in range(4)]
        if i>=8:
            w[2]=4095
        result.append(tuple(w))
    return result


def covariance(rows,y,x,im,grid,bill):
    # Reconstruct prior covariances directly from population second moments.
    static={}
    variable=any(static.setdefault(w[-1],b)!=b for w,b in rows)
    comp=[]
    weights=[]
    for i,(a,b) in enumerate(((0,12),(12,1332),(1332,2652))):
        if i!=2 and variable:continue
        q=np.vstack((x[:,a:b],im[:,a:b],grid[:,a:b]))
        agg=q.sum(1)
        means=agg*(8/(b-a))
        f=8*(1320-8)/(1320-1)/(b-a)
        cov=f*(q@q[:32].T-np.outer(agg,agg[:32])/(b-a))
        K=cov[:16,:16]+np.eye(16)*.05
        delta=y-means[:16]
        innovation=np.linalg.solve(K,delta)
        posterior=means[16:]+cov[16:,:16]@innovation
        residual=cov[16:,16:]-cov[16:,:16]@np.linalg.solve(K,cov[:16,16:])
        comp.append((posterior,residual))
        weights.append(-.5*(delta@innovation+np.linalg.slogdet(K)[1]))
    prior=np.exp(weights-np.max(weights))
    prior/=prior.sum()
    center=sum(p*m for p,(m,k) in zip(prior,comp,strict=True))
    fluctuation=sum(p*np.outer(m-center,m[:16]-center[:16]) for p,(m,k) in zip(prior,comp,strict=True))
    pooled=sum(p*k for p,(m,k) in zip(prior,comp,strict=True))+fluctuation
    sigma=pooled[:16]+np.eye(16)*.05
    cross=pooled[16:]
    check(np.allclose(sigma,sigma.T,rtol=0,atol=1e-10) and np.linalg.eigvalsh(sigma)[0]>.04999999,
          "conditional observation covariance")
    bill["mixtures"]+=1
    bill["dynamic"]+=int(variable)
    bill["between_nonzero"]+=int(np.max(abs(fluctuation))>1e-10)
    # Compare with the implementation under review only after recomputing.
    ll,ff=observed.directions(rows,imaginary())
    check(np.allclose(ll@ll.T,sigma,atol=1e-9,rtol=0),"within and between law covariance")
    check(np.allclose(ff@ll.T,cross,atol=1e-9,rtol=0),"cross covariance")
    return sigma,cross


class Trial:
    """Mean and reply response in raw measurement coordinates."""
    def __init__(self,grid,gram,target,x,y,uncertainty=None):
        self.q=grid
        self.p=gram
        self.x=x
        self.b=y
        self.t=target
        self.scenarios=None
        if uncertainty is None:
            self.labels=y[:,None]
            self.goals=target[:,None]
            self.D=np.ones((1,1))
            self.constant=0.
        else:
            sf,c=uncertainty
            self.labels=np.column_stack((y,np.vstack((np.zeros((16,16)),np.eye(16)))))
            self.goals=np.column_stack((target,c))
            self.D=np.eye(17)
            self.D[1:,1:]=sf
            regression=np.linalg.solve(sf,c.T).T
            self.constant=float(np.sum(c*regression))
            # Symmetric quadrature in the principal directions, with exactly
            # the independently reconstructed first and second moments.
            eig,v=np.linalg.eigh(sf)
            d=v*np.sqrt(16*eig)
            shocks=np.column_stack((d,-d))
            self.scenarios=(y[:,None]+np.vstack((np.zeros_like(shocks),shocks)),
                            target[:,None]+regression@shocks)
        self.cross=grid.T@self.goals

    def prepare(self,keep):
        # Eliminate the last common coefficient. Reduced columns are
        # differences against this anchor, with ridge penalty I+11'.
        pivot=keep[-1]
        X=self.x
        A=X-X[:,[pivot]]
        R=A[:,keep[:-1]]
        b=self.labels.copy()
        b[:,0]-=8*X[:,pivot]
        u=R.T@b
        u[:,0]+=8
        linear=R.T@A+1
        mat=R.T@R+np.eye(len(keep)-1)+1
        sol=np.linalg.solve(mat,np.column_stack((u,linear)))
        v=sol[:,:b.shape[1]]
        d=sol[:,b.shape[1]:]
        rem=-v.sum(axis=0)
        rem[0]+=8
        base=np.vstack((v,rem))
        shift=np.vstack((d,1-d.sum(0)))
        q=self.q[:,keep]
        pred=q@base
        error=(self.t-pred[:,0])@(self.t-pred[:,0])
        if self.scenarios is not None:
            response=pred[:,1:]
            error+=self.constant+np.sum(response*(response@self.D[1:,1:]-2*self.goals[:,1:]))
        rhs=A.T@b-linear.T@v
        rhs[:,0]+=8
        norm=np.sum(A*A,axis=0)+2-np.sum(linear*d,axis=0)
        check(norm.min()>=1.-1e-9,"border curvature")
        # Proxy-residual inner products evaluated on the common Gram basis.
        columns=self.p[:,keep]
        potential=self.cross-columns@(base@self.D)
        corr=potential-shift.T@potential[keep]
        size=np.diag(self.p)+np.sum(shift*(columns[keep]@shift-2*columns.T),axis=0)
        lift=rhs/norm[:,None]
        gains=(lift*(2*corr-size[:,None]*(lift@self.D))).sum(axis=1)
        self.context=keep,A,linear,d,shift,rhs,norm,corr,size,error
        return gains

    def pairs(self,left,right):
        # Solve each two-by-two Schur complement analytically.
        keep,A,linear,d,shift,rhs,norm,corr,size,base=self.context
        a,b=norm[left],norm[right]
        u=np.sum(A[:,left]*A[:,right],axis=0)+1-np.sum(linear[:,left]*d[:,right],axis=0)
        det=a*b-u*u
        check(np.min(det)>0,"joint curvature")
        l=(b[:,None]*rhs[left]-u[:,None]*rhs[right])/det[:,None]
        r=(a[:,None]*rhs[right]-u[:,None]*rhs[left])/det[:,None]
        idx,inv=np.unique(np.r_[left,right],return_inverse=True)
        residual=self.q[:,idx]-self.q[:,keep]@shift[:,idx]
        gram=residual.T@residual
        dot=gram[inv[:len(left)],inv[len(left):]]
        gain=(2*(l*corr[left]+r*corr[right])-l*(l@self.D)*size[left,None]
              -r*(r@self.D)*size[right,None]-2*dot[:,None]*l*(r@self.D)).sum(1)
        return base-gain

    def explicit(self,options,bill):
        # Full candidate-specific constrained fits, including ± synthetic
        # replies when integrating risk. No reuse of the bordered solve.
        x=self.x.T[options]
        g=self.q.T[options]
        labels,targets=(self.labels,self.goals) if self.scenarios is None else self.scenarios
        size=options.shape[1]
        M=np.ones((len(x),size+1,size+1))
        M[:,:size,:size]=x@x.transpose(0,2,1)+np.eye(size)
        M[:,size,size]=0
        f=np.full((len(x),size+1,labels.shape[1]),8.)
        f[:,:size]=x@labels
        w=np.linalg.solve(M,f)[:,:size]
        check(np.max(abs(w.sum(1)-8))<1e-9,"weight sums")
        if self.scenarios is not None:
            check(np.max(abs((w[:,:,:16]-w[:,:,16:]).sum(1)))<1e-9,"direction sums")
            bill["signed_fits"]+=len(w)*32
        else:
            bill["mean_fits"]+=len(w)
        err=w.transpose(0,2,1)@g-targets.T
        return np.sum(err*err,axis=2).mean(1)


def replay(start,stages,log,bill,direct):
    taken=list(start)
    check(len(set(taken))==len(taken)==16,"start size")
    n=0
    for (i,j),row in zip(LOCATIONS,log,strict=True):
        keep=[v for pos,v in enumerate(taken) if pos not in (i,j)]
        score=sum(s.prepare(keep) for s in stages)
        score[taken]=-np.inf
        chosen=np.lexsort((np.arange(len(score)),-score))[:16].tolist()
        same(chosen,row["short"],"one-slot ranking")
        bill["short_boundary_ties"]+=int((score==score[chosen[-1]]).sum()>1)
        universe=sorted([*chosen,taken[i],taken[j]])
        pairs=list(combinations(universe,2))
        left,right=np.array(pairs).T
        values=sum(s.pairs(left,right) for s in stages)/len(stages)
        old_ix=pairs.index(tuple(sorted((taken[i],taken[j]))))
        pos=int(values.argmin())
        if values[old_ix]-values[pos]<=1.e-9:
            pos=old_ix
        else:
            taken[i],taken[j]=pairs[pos]
            n+=1
        if direct or len(stages)==2 and stages[1].scenarios is not None:
            use=slice(None) if direct else [pos]
            options=np.array([keep+list(pair) for pair in pairs])[use]
            cold=sum(s.explicit(options,bill) for s in stages)/len(stages)
            check(np.max(np.abs(cold-values[use]))<1e-7,"cold paired solutions")
            bill["joint_differential"]+=len(options)
        same([taken[i],taken[j]],row["chosen"],"joint choice")
        check(abs(row["before"]-values[old_ix])<1e-7 and abs(row["after"]-values[pos])<1e-7,"trace costs")
        bill.update(moves=1,singles=len(score)-16,paired=len(pairs),loss_terms=len(stages)*len(pairs))
    bill["changed_pairs"]+=n
    return tuple(taken),n


def evaluate(root,models,proxy,g,gram,probe,im,group,law):
    bill=Counter()
    rows=old.facts(root,group,law)
    system=old.system(group,law)
    check(all(old.source(system,w)==v for w,v in rows),"meter")
    flip=system[-1]
    paid=tuple(tuple(w) for w,v in rows)
    y=np.array([8-v if flip else v for w,v in rows],float)
    x=old.design(paid)
    goals=old.words(817121+group)
    actual=np.array([old.source(system,w) for w in goals])
    check(set(proxy).isdisjoint(goals),"future leak")
    bill["imagined_overlap"]+=len(set(probe)&set(paid))
    cov=covariance(rows[:16],y[:16],x[:16],im,g,bill)
    assets={}
    receipts={}
    for name in MODELS:
        doc=f"{group}-{law}-{name}.json"
        record,time=read(root/"anticipate"/doc)
        past=read(root/"transfer"/doc)[0]
        receipts[name]=digest(record)
        results={}
        check(time["wall"]>=0 and min(time["early"].values())>=0 and min(time["late"].values())>=0,
              "runtime fields")
        for cap in (16,32):
            raw=record[str(cap)]
            data=rows[:cap]
            w=paid[:cap]
            labels=y[:cap]
            X=x[:cap]
            net=models[name]
            same(raw["paid"],digest(data),"lock prefix")
            old_log=past[str(cap)]
            ids=[LOOKUP[tuple(v)] for v in old_log["terms"]]
            same(ids,raw["start"],"start point")
            target=old.response(net,w,labels,X,proxy,g)
            same(digest(target.astype("<f8").tobytes()),old_log["proxy"],"proxy from paid prefix")
            current=Trial(g,gram,target,X,labels)
            if cap==16:
                pred=old.response(net,w,labels,X,probe,im)
                A=np.vstack((X,im))
                b=np.r_[labels,pred]
                mean=Trial(g,gram,target,A,b)
                full=Trial(g,gram,target,A,b,cov)
                variants=dict(current=[current],mean=[current,mean],full=[current,full])
            else:
                variants=dict(fresh=[current])
            same(sorted(raw),sorted(["paid","start",*variants]),"variants")
            bill["locks"]+=1
            for mode,stages in variants.items():
                arm=raw[mode]
                try:
                    q,num=replay(ids,stages,arm["edits"],bill,group==0 and law in ("store","select"))
                except ValueError as err:
                    raise ValueError((group,law,name,mode)) from err
                same([old.DIC[j] for j in q],arm["terms"],"terms")
                signature,size,vm=old.export(q)
                same([signature,size],[arm["raw"],arm["size"]],"program encoding")
                fit=old.traces(vm,paid,q)
                held=old.traces(vm,goals,q)
                check(np.array_equal(fit,x[:,q]),"features")
                bill.update(graphs=1,trace_steps=32*4+256*8)
                same(sorted(arm["score"]),["16","32"] if cap==16 else ["32"],"grade coverage")
                for k in ((16,32) if cap==16 else (32,)):
                    mark=arm["score"][str(k)]
                    answer=old.score(mark,fit[:k],y[:k],held,actual,flip)
                    stage="frozen" if cap==16 and k==32 else str(k)
                    results[mode,stage]=dict(ids=q,hits=mark["hits"],pred=answer,correct=(answer==actual),
                                             changes=num,measured=mark["measured"],absolute=mark["absolute"])
                    bill["grades"]+=1
            for k in ((16,32) if cap==16 else (32,)):
                entry=old_log["score"][str(k)]
                pred=np.array(list(map(int,entry["predictions"])))
                check(entry["hits"]==int((pred==actual).sum()),"initial score")
                stage="frozen" if cap==16 and k==32 else str(k)
                results["initial",stage]=dict(ids=tuple(ids),hits=entry["hits"],pred=pred,correct=pred==actual,
                    changes=0,measured=entry["measured"],absolute=entry["absolute"])
        assets[name]=results
    return assets,receipts,bill


def provenance(root):
    # Reuse the reviewed transfer commitments, omitting machine-local timing.
    expected={f"{i}-{k}-{n}.json" for i in range(16) for k in old.LAWS for n in MODELS}
    check({p.name for p in (root/"anticipate").glob("*.json")}==expected,"anticipated panel")
    records=[]
    for g in range(16):
        for k in old.LAWS:
            receipts={m:digest(read(root/"transfer"/f"{g}-{k}-{m}.json")[0]) for m in old.CONFIG}
            records.append((g,k,receipts))
    same(digest(records),read(Path(old.__file__).with_suffix(".json"))["case_records"],"early editor receipt")
    paths=old.FILES+["aggregate/anticipate.py","lab/anticipate.py"]
    for name in MODELS:
        saved=read(root/"anticipate"/(name+".key"))
        same(saved["files"],{p:digest(Path(p).read_bytes()) for p in paths},"implementation key")
        same(saved["net"],read(root/"transfer"/(name+".key"))["net"],"forecast source")
    same(imaginary(),observed.imaginary(),"imaginary inputs")


def change(x,y):
    return dict(program=int(x["ids"]!=y["ids"]),new_terms=len(set(x["ids"])-set(y["ids"])),
                changed=int((x["pred"]!=y["pred"]).sum()),repaired=int((x["correct"]&~y["correct"]).sum()),
                lost=int((y["correct"]&~x["correct"]).sum()),delta=x["hits"]-y["hits"],
                won=int(x["hits"]>y["hits"]),lower=int(x["hits"]<y["hits"]))


def summarize(root,stream):
    stats=Counter()
    totals=defaultdict(Counter)
    contrasts=defaultdict(Counter)
    sealed=[]
    order=[(g,k) for g in range(16) for k in old.LAWS]
    for (g,k),(result,doc,bill) in zip(order,stream,strict=True):
        stats.update(bill)
        sealed.append([g,k,doc])
        for name,arms in result.items():
            same(digest(read(root/"anticipate"/f"{g}-{k}-{name}.json")[0]),doc[name],"unchanged lock")
            for (mode,stage),r in arms.items():
                totals[f"{k}/{name}/{mode}/{stage}"].update(
                    hits=r["hits"],absolute=r["absolute"],measured=r["measured"],moves=r["changes"])
        if k=="keep":previous=result
        if k=="invert":
            for name,arms in result.items():
                for key,after in arms.items():
                    before=previous[name][key]
                    check(before["ids"]==after["ids"] and (before["pred"]+after["pred"]==8).all(),"recoding")
                    stats["recoding_checks"]+=1
        if k not in ("select","store"):continue
        live=result["live"]
        for stage in ("16","frozen"):
            r=live["full",stage]
            for n,mode in (("live","initial"),("live","current"),("live","mean"),
                           ("gaussian","full"),("shuffled","full")):
                b=result[n][mode,stage]
                contrasts[f"{k}/{stage}/full-minus-{n}-{mode}"].update(change(r,b))
        for n in MODELS:
            base=result[n]
            contrasts[f"{k}/{n}/rebuild-minus-full"].update(change(base["fresh","32"],base["full","frozen"]))
            contrasts[f"{k}/{n}/rebuild-minus-initial"].update(change(base["fresh","32"],base["initial","32"]))
    return dict(checks=stats,scores=dict(totals),contrasts=dict(contrasts),commitments=digest(sealed))


def inspect(root):
    provenance(root)
    models=old.modelbank(root)
    probe=imaginary()
    proxy=old.words(847121)
    g,im=old.design(proxy),old.design(probe)
    gram=g.T@g
    values=(evaluate(root,models,proxy,g,gram,probe,im,i,k) for i in range(16) for k in old.LAWS)
    return summarize(root,values)


if __name__=="__main__":
    print(old.encode(inspect(Path(sys.argv[1]))).decode())
