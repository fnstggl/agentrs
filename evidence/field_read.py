"""Bootstrap independent recipients and procedure lineages, never individual presses."""
import json,sys
import numpy as np
from pathlib import Path


def paired(a,b):
    d=a-b
    assert d.shape[1] in (1,5)
    r=np.random.default_rng(615625)
    ri=r.integers(len(d),size=(10000,len(d)))
    means=d[ri].mean(1)
    cols=r.integers(d.shape[1],size=means.shape)
    boot=np.take_along_axis(means,cols,axis=1).mean(1)
    return np.round([d.mean(),*np.quantile(boot,[.025,.975]),d.mean(0).min(),d.mean(0).max()],6).tolist()


def analyze(fname):
    rows=[json.loads(l) for l in Path(fname).read_text().splitlines()]
    human="human" in rows[0]
    get=lambda k,m: np.array([r[k][m] for r in rows])
    arms=[k for k in rows[0] if isinstance(rows[0][k],dict)]
    out={"n":len(rows),"mismatches":sum(r.get("different",0) for r in rows),
         "edges":np.mean([r["edges"] for r in rows],0).round(2).tolist()}
    for m in rows[0]["live"]:
        x={k:get(k,m) for k in arms}
        good=-1 if "regret" in m else 1
        tab={"mean":{k:round(a.mean(),6) for k,a in x.items()}}
        for p in ("live","kg"):
            tab[p]={k:paired(good*x[p],good*a) for k,a in x.items() if k!=p}
        if human:tab["human_control"]=paired(good*x["sample"],good*x["human"])
        out[m]=tab
    return out


if __name__=="__main__":
    print(json.dumps({k:analyze(f"field_{k}.jsonl") for k in sys.argv[1:]},indent=1))
