"""Post hoc restriction to threshold selection. Only cache transfer panels."""
import numpy as np
import json,sys
from duel_grade import winners
from duel import fit,score,program,observe
from duel_world import jobs


def compare(train,test,g):
    m=fit(train,g)
    x,y=observe(train,g)
    k=x.shape[1]
    a=np.arange(k)
    off=a[:,None]!=a
    same=a[:,None]//9==a//9
    # Independent branch evaluation from the recorded terminal actions.
    W=np.zeros((k,2,k))
    for i in range(k):
        for b in range(2):
            mask=x[:,i]==b
            choices=m["leaf"][i,b,a,x[mask]]
            W[i,b]=np.take_along_axis(y[mask],choices,axis=1).sum(0)/len(y)
    W[~off[:,None,:].repeat(2,axis=1)]=-np.inf
    def best(V):
        i=V.max(2).sum(1).argmax()
        return i,V[i].argmax(1)
    free=best(W)
    assert np.isclose(W[free[0],np.arange(2),free[1]].sum(),m["fitted"][-1])
    mono=best(np.where(same[:,None,:],W,-np.inf))
    different=best(np.where(~same[:,None,:],W,-np.inf))
    # Precommit both method identities but allow the second threshold to
    # depend on the first bit. Maximize jointly over both identities.
    by=W.reshape(k,2,k//9,9)
    select=by.max(3).sum(1)
    i,j=np.unravel_index(select.argmax(),select.shape)
    locked=(i,j*9+by[i,:,j].argmax(1))
    plan=m["policies"]["plan"]
    def grade(p):return score(m,test,p)[0].mean()
    result={name:float(grade(p)) for name,p in
            zip(("mono","different","locked","plan","fixed"),(mono,different,locked,plan,m["policies"]["fixed"]))}
    for name,pols in [("live",[program(w["live"]["graph"],m["F"]) for w in winners]),("plan",[plan])]:
        result[name+"_branch"]=float(np.mean([j[0]//9!=j[1]//9 for _,j in pols]))
        result[name+"_threshold_only"]=float(np.mean([(j[0]!=j[1] and j[0]//9==j[1]//9) for _,j in pols]))
        result[name+"_same"]=float(np.mean([np.all(j//9==i//9) for i,j in pols]))
        for p in pols:
            orig=score(m,test,p)
            score(m,test,p,cross=True)
            restored=score(m,test,p)
            for l,r in zip(orig,restored):np.testing.assert_array_equal(l,r)
    return result


def run(domain):
    for line in open("duel_"+domain+".jsonl"):
        r=json.loads(line)
        z=jobs(domain,896,r["seed"])
        out={g:compare(z[:512],z[512:],g) for g in ("deploy","predict")}
        for g in out:
            for k in ("fixed","plan"):
                assert abs(r["scores"]["512"][g][k]-out[g][k])<1e-10
        print(json.dumps(out,separators=(",",":")),flush=True)


def main():
    rng=np.random.default_rng(887)
    for domain in ("cache","phases"):
        data=[json.loads(l) for l in open("duel_methods_"+domain+".jsonl")]
        assert len(data)==16
        ix=rng.integers(16,size=(10000,16))
        for g in ("deploy","predict"):
            print(domain,g)
            def col(k):
                v=np.array([r[g][k] for r in data])
                return (100-v)*100 if g=="predict" and "_" not in k else v
            print({k:round(float(col(k).mean()),5) for k in data[0][g]})
            for k in ("mono","locked","different"):
                d=(col("plan")-col(k))*(1 if g=="deploy" else -1)
                print("plan gain over",k,np.round(np.r_[d.mean(),np.percentile(d[ix].mean(1),[2.5,97.5])],5))


if __name__=="__main__":
    if len(sys.argv)>1:run(sys.argv[1])
    else:main()
