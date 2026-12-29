"""Exploratory factorial swap. Same raw jobs, two independent record counts.
Compute deployment again using an explicit per-branch fit instead of the
vectorized leaf tensor. Recreate each panel from seeds, check locked scores.
"""
import numpy as np
import json,sys
from duel_world import jobs
from duel_grade import winners
from duel import fit,program


def testbits(z):
    return np.column_stack([z[:,0,j]>=v for j in range(z.shape[2]) for v in range(10,100,10)])


def rewards(z,g):
    pay=sum(z[:,i,:] for i in range(1,5))/4
    if g=="deploy":return pay
    return np.column_stack([100-(pay.mean(1)-v)**2/100 for v in range(0,101,5)])


def direct(practice,test,g,pol,cross=False):
    x,y=testbits(practice),rewards(practice,g)
    xt,yt=testbits(test),rewards(test,g)
    i,(left,right)=pol
    out=np.full(len(test),-1,int)
    for b in (0,1):
        j=int((left,right)[1-b if cross else b])
        for c in (0,1):
            m=(x[:,i]==b)&(x[:,j]==c)
            if not y[m].sum():m=(x[:,i]==b)
            if not y[m].sum():m=np.ones(len(x),bool)
            scores=y[m].sum(0)
            out[(xt[:,i]==b)&(xt[:,j]==c)]=scores.argmax()
    assert out.min()>=0
    return float(yt[np.arange(len(yt)),out].mean())


def audit(row):
    domain,s=row["domain"],row["seed"]
    z=jobs(domain,896,s)
    results={}
    for g in ("predict","deploy"):
        d={}
        for n in (16,512):
            m=fit(z[:n],g)
            policies=m["policies"]
            policies={k:[p] for k,p in policies.items() if k in ("plan","fixed","myopic")}
            policies["live"]=[program(w["live"]["graph"],m["F"]) for w in winners]
            for k,ps in policies.items():
                for size in (16,512):
                    key=k+"_"+str(n)+"_"+str(size)
                    delta=np.mean([direct(z[:size],z[512:],g,p) for p in ps])
                    d[key]=float(delta)
                    if n==size:
                        d["diff_"+key]=float(delta-row["scores"][str(n)][g][k])
                if k in ("plan","live"):
                    x=np.mean([direct(z[:n],z[512:],g,p,True) for p in ps])
                    d[f"flip_{k}_{n}_{n}"]=float(x-row["scores"][str(n)][g]["cross" if k=="live" else "plan_cross"])
        results[g]=d
    return results


def summarize():
    rng=np.random.default_rng(3231)
    for domain in ("cache","phases","compress"):
        a=[json.loads(l) for l in open("duel_swap_"+domain+".jsonl")]
        assert len(a)==16
        ix=rng.integers(16,size=(10000,16))
        for goal in ("predict","deploy"):
            print(domain,goal)
            def summary(x):return np.round(np.r_[x.mean(),np.percentile(x[ix].mean(1),[2.5,97.5])],6)
            print("max mismatch",max(abs(v) for r in a for k,v in r[goal].items() if k.startswith(("diff","flip"))))
            for name in ("live","plan","myopic","fixed"):
                x,y,w,z=[np.array([r[goal][name+"_"+k] for r in a])
                         for k in ("16_16","16_512","512_16","512_512")]
                mult=100 if goal=="predict" else 1
                print(name,"total",summary(mult*(z-x)),"chooser",summary(mult*(z-y)),
                      "reader",summary(mult*(y-x)),"chooser early",summary(mult*(w-x)))


if __name__=="__main__":
    if len(sys.argv)>1:
        for l in open("duel_"+sys.argv[1]+".jsonl"):
            print(json.dumps(audit(json.loads(l)),separators=(",",":")),flush=True)
    else:summarize()
