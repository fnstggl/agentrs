"""Paired evaluation. Do not use test fits to choose or update policies."""
import json,sys
import numpy as np
from duel import fit,score,program,observe
from duel_world import jobs

winners=json.load(open("duel_winners.json"))


def one(train,test):
    models={g:fit(train,g) for g in ("deploy","predict")}
    result={}
    for goal,m in models.items():
        other=models["deploy" if goal=="predict" else "predict"]
        P=m["policies"]
        rows={}
        def run(key,p,mode="two",cross=False):
            r,j,a=score(m,test,p,mode,cross)
            rows[key]=float(r.mean())
            return j,a
        for key,p in P.items():
            run(key,p,key)
        run("balance",program(1,m["F"]))
        run("plan_cross",P["plan"],cross=True)
        run("plan_other",other["policies"]["plan"])
        rows["plan_branches"]=int(np.ptp(P["plan"][1])>0)
        for i,w in enumerate(winners):
            graph=w["live"]["graph"]
            live=program(graph,m["F"])
            blind=program(w["blind"]["graph"],m["F"],True)
            assert blind[1][0]==blind[1][1]
            b,a=run("live"+str(i),live)
            c,d=run("cross"+str(i),live,cross=True)
            run("blind"+str(i),blind)
            o=program(graph,other["F"])
            run("other"+str(i),o)
            assert np.array_equal(a,score(m,test,live)[2])
            rows["first_change"+str(i)]=int(live[0]!=o[0])
            rows["second_change"+str(i)]=float((b!=c).mean())
            rows["output_change"+str(i)]=float((a!=d).mean())
        for key in ["live","blind","other","cross","first_change","second_change","output_change"]:
            rows[key]=float(np.mean([rows[key+str(i)] for i in range(len(winners))]))
        result[goal]=rows
    return result


def grade(domain,seeds):
    for s in seeds:
        z=jobs(domain,896,s)
        test=z[512:]
        # Full deployment utility of both families of trees fitted to
        # evaluation outcomes. Descriptive empirical ceilings only.
        diag={g:fit(test,g)["fitted"] for g in ("deploy","predict")}
        y={str(n):one(z[:n],test) for n in (16,128,512)}
        # Same first 16 repeated 32 times. Exact repeated application of
        # the empirical estimator can change tie breaks numerically.
        y["repeat"]=one(np.tile(z[:16],(32,1,1)),test)
        print(json.dumps(dict(domain=domain,seed=s,oracle=diag,scores=y),
                         separators=(",",":")),flush=True)


def summarize():
    out={}
    for idx,domain in enumerate(("compress","cache","phases")):
        rows=[json.loads(s) for s in open("duel_"+domain+".jsonl")]
        assert [r["seed"] for r in rows]==list(range(15201+100*idx,15217+100*idx))
        rng=np.random.default_rng(1278)
        ij=rng.integers(len(rows),size=(10000,len(rows)))
        def ci(x):
            return np.round([x.mean(),*np.percentile(x[ij].mean(1),[2.5,97.5])],6).tolist()
        for g in ("predict","deploy"):
            def col(key,n="512"):
                return np.array([r["scores"][n][g][key] for r in rows])
            def diff(a,b):
                return ci(col(a)-col(b))
            diag=np.array([r["oracle"][g] for r in rows])
            d={"oracle":diag.mean(0).tolist(),"oracle_gap":ci(diag[:,4]-diag[:,2]),
               "mean":{k:round(float(col(k).mean()),6) for k in rows[0]["scores"]["512"][g]},
               "curves":{k:[float(col(k,n).mean()) for n in ("16","128","512","repeat")]
                         for k in ("zero","fixed","plan","myopic","live","blind")},
               "paired":{k+"-"+c:diff(k,c) for k,cs in
                         [("plan",["zero","one","fixed","myopic","plan_cross","plan_other"]),
                          ("live",["zero","one","fixed","myopic","balance","plan","blind","cross","other"])]
                         for c in cs}}
            for k in ("live","plan","fixed"):
                for n in ("16","128","repeat"):
                    d["paired"][k+"-vs-"+n]=ci(col(k)-col(k,n))
            out[domain+"_"+g]=d
    print(json.dumps(out,indent=1))


if __name__=="__main__":
    if len(sys.argv)<2:summarize()
    else:
        domain=sys.argv[1]
        start=15201+100*["compress","cache","phases"].index(domain)
        grade(domain,range(start,start+16))
