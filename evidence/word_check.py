"""Read only saved graphs and simulation seeds. Test finite-horizon and
all-horizon equivalence after selection, with zero feedback to the policy.
"""
from word_exact import audit
from word_stats import read
from word_world import rail,software
import numpy as np
import json


def go():
    results={}
    panels=read()
    for j,domain in enumerate(("pair","coupled","queue2","queue3")):
        for method in (["live","mixed"] if j>=2 else ["live"]):
            out=[]
            for p in panels:
                base=30000000+p["i"]*10000
                for k,r in enumerate(p["rows"][domain]):
                    wseed=base+1000+j*10+k
                    seed=base+2000+j*10+k
                    actor=r.get("export" if method=="live" else "mixed_export")
                    if not actor:
                        out.append(None)
                        continue
                    test=audit(domain,wseed,actor)
                    def predict(w):
                        idx=0
                        path=[actor["labels"][0]]
                        for a in w:
                            idx=actor["graph"][idx][a]
                            path.append(actor["labels"][idx])
                        return tuple(path)
                    truth=rail(wseed,domain) if j<2 else software(wseed,j)
                    failure=test["witness"]
                    if failure is not None:assert predict(failure)!=truth(failure)
                    stream=np.random.default_rng(seed+3000000)
                    words=stream.integers(4,size=(96,14))
                    n=sum(predict(w)[-1]==truth(w)[-1] for w in words)
                    assert abs(n/96-r[method])<1.e-12
                    if test["exact"]:assert n==96
                    out.append(test)
            valid=[q for q in out if q]
            results[domain+"_"+method]=dict(count=len(out),exports=len(valid),
                exact=sum(q["exact"] for q in valid),iso=sum(q["isomorphic"] for q in valid),
                both=sum(q["isomorphic"] and q["exact"] for q in valid),
                rows=out)
    return results


if __name__=="__main__":print(json.dumps(go(),separators=(",",":")))
