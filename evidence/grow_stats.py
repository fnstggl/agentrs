"""Aggregate whole practice histories, keeping failures in each arm."""
import json
import numpy as np

def summarize(rows,kind):
    H=[[r["rows"][kind+str(n)] for n in (3,4,5)] for r in rows]
    keys=[k for k,v in H[0][0].items() if isinstance(v,(int,float))]
    cells={k:np.array([[r[k] for r in h] for h in H],float) for k in keys}
    if kind=="queue":
        for j in range(4):
            cells["distinguished"+str(8*(j+1))]=np.array([[r["discovered"][j] for r in h] for h in H])
    sample=np.random.default_rng(1234).integers(len(H),size=(20000,len(H)))
    def effect(d):
        z=d.mean(1)
        return [float(z.mean()),*np.quantile(z[sample].mean(1),[.025,.975]).tolist()]
    means={k:v.mean(0).tolist() for k,v in cells.items()}
    pairs={}
    for k in ["blind","swap","random","random64","random128","entropy","merge","early","recall","alias","wrong","alias_reader","early_reader","wrong_reader","recall_reader","8"]:
        for suffix in ("","_exact","_goal"):
            if k+suffix in cells:
                pairs[k+suffix]=effect(cells["live"+suffix]-cells[k+suffix])
    pairs["structure_gain"]=effect(cells["structure_gain"])
    i=int(kind=="other")
    return dict(means=means,paired=pairs,source_moves=np.mean([r["history"][i]["moves"] for r in rows]),
                banks=[r["history"][i] for r in rows])

if __name__=="__main__":
    data=[json.loads(l) for j in range(4) for l in open(f"grow_panel{j}.jsonl")]
    assert [r["i"] for r in data]==list(range(32))
    print(json.dumps({k:summarize(data,k) for k in ("queue","other")},indent=1))
