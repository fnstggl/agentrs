"""Post hoc localization of the failure on scanned workloads."""
import numpy as np
import json
from duel import score,fit,program,compile_graph,observe
from duel_grade import winners
from duel_world import jobs


def second(tree,i,F):
    s=compile_graph(tree)(F)
    v=s[[1+2*i,2+2*i]].copy()
    v[:,i]=-np.inf
    return v.argmax(1)


def inspect(row):
    z=jobs("phases",896,row["seed"])
    result={}
    for g in ("predict","deploy"):
        m=fit(z[:512],g)
        F=m["F"]
        x=observe(z[:512],g)[0]
        def grade(p):
            r=score(m,z[512:],p)[0].mean()
            return float(100*(100-r) if g=="predict" else r)
        vals=[]
        for wi,w in enumerate(winners):
            t=w["live"]["graph"]
            l=program(t,F)
            h=m["policies"]["myopic"]
            vals.append(dict(live=grade(l),myopic=grade(h),
                             first_only=grade((l[0],second(0,l[0],F))),
                             second_only=grade((h[0],second(t,h[0],F))),
                             method=l[0]//9,threshold=(l[0]%9+1)*10,
                             probability=float(x[:,l[0]].mean()),
                             relative_gain=float(F[0,0,l[0]]/max(1e-12,F[0,0].max()))))
            expected=row["scores"]["512"][g]["live"+str(wi)]
            assert abs(vals[-1]["live"]-(100*(100-expected) if g=="predict" else expected))<1e-9
        result[g]=vals
    return result


if __name__=="__main__":
    for line in open("duel_phases.jsonl"):
        print(json.dumps(inspect(json.loads(line)),separators=(",",":")),flush=True)
