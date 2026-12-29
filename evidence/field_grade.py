"""Aggregate public human comparison without publishing individual responses."""
import numpy as np
import json
from pathlib import Path
from field_read import paired,analyze

def human(rows):
    groups=np.array([r["cluster"] for r in rows])
    def report(m,keys):
        x={k:np.array([r[k][m] for r in rows]) for k in keys}
        def matched(a,b):
            d=x[a]-x[b]
            if "regret" in m:d=-d
            clusters=np.stack([d[groups==k].mean(0) for k in np.unique(groups)])
            loo=(d.sum(0)-d)/(len(d)-1)
            return dict(participant=paired(d,0),schedule=paired(clusters,0),
                        leave_one=np.round([loo.mean(1).min(),loo.mean(1).max()],6).tolist())
        return dict(mean={k:round(a.mean(),6) for k,a in x.items()},
                    live={k:matched("live",k) for k in x if k!="live"},
                    kg={k:matched("kg",k) for k in x if k!="kg"},
                    sample_human=matched("sample","human") if "human" in x else None)
    out={"n":len(rows),"schedules":len(np.unique(groups))}
    for m in rows[0]["live"]:
        keys=[k for k,v in rows[0].items() if isinstance(v,dict) and m in v]
        out[m]=report(m,keys)
    return out


if __name__=="__main__":
    rows=[json.loads(l) for l in Path("field_human.jsonl").read_text().splitlines()]
    assert len(rows)==31
    data={"human":human(rows)}
    for kind in ("compress","cache"):
        data[kind]=analyze(f"field_{kind}.jsonl")
        assert data[kind]["n"]==16
    print(json.dumps(data,separators=(',',':')))
