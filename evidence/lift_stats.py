"""Paired estimates, one unit per independently acquired source bank."""
import numpy as np
import json

def stats(data):
    idx=np.random.default_rng(4611).integers(len(data),size=(20000,len(data)))
    def interval(x):
        m=x.mean(1)
        return [float(m.mean()),*np.quantile(m[idx].mean(1),[.025,.975]).tolist()]
    def cell(kind):
        items=[q["scores"][kind] for q in data]
        keys=set.intersection(*(set(r) for h in items for r in h))-{"example"}
        values={k:np.array([[r[k] for r in h] for h in items]) for k in sorted(keys)}
        main=values["live"]
        eq=main[:,:,0]
        diff={k:interval(eq-z[:,:,0]) for k,z in values.items() if z.ndim==3}
        fresh={k:interval(main[:,:,3]-z[:,:,3]) for k,z in values.items() if z.ndim==3}
        settle=main[:,:,6]
        return dict(means={k:z.mean((0,1)).tolist() for k,z in values.items()},
                    exact=[int(e.sum()) for e in eq.T],live_gain=diff,fresh_gain=fresh,
                    agreement=int(settle.sum()),
                    false_agreement=int((settle*(1-values["live_stop"][:,:,0])).sum()),
                    stopped_early=int((main[:,:,5]<32).sum()))
    return dict(moves=np.mean([sum(c[0] for c in r["acquisition"]) for r in data]),
                accepted=sum(int(c[1]) for r in data for c in r["acquisition"]),
                cpu=sum(q["practice_cpu"] for q in data),
                tasks={k:cell(k) for k in data[0]["scores"]})

if __name__=="__main__":
    samples=[json.loads(l) for j in range(4) for l in open(f"lift{j}.jsonl")]
    assert [r["i"] for r in samples]==list(range(32))
    print(json.dumps(stats(samples),indent=1))
