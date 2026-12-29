import numpy as np
import json

keys="later plain first fixed static foreign blind trained swap old chooser reader".split()


def summary(data):
    idx=np.random.default_rng(99).integers(len(data),size=(20000,len(data)))
    def paired(x):
        x=x.mean(1)
        q=x[idx].mean(1)
        return np.array([x.mean(0),*np.quantile(q,[.025,.975],axis=0)]).round(6).tolist()
    def report(group):
        z=[row["arms"][group] for row in data]
        arrays={key:np.asarray([[r[key] for r in h] for h in z]) for key in keys}
        true=arrays["later"]
        def metric(k):
            return dict(means={a:v[:,:,:,k].mean((0,1)).round(6).tolist() for a,v in arrays.items()},
                    later_gain={a:paired(true[:,:,:,k]-v[:,:,:,k]) for a,v in arrays.items()})
        return dict(exact=metric(0),accuracy=metric(1),refit=metric(3),
                    fallback=true[:,:,:,4].mean((0,1)).tolist(),
                    cpu={key:np.mean([r[key+"_cpu"] for h in z for r in h]) for key in keys[:-2]},
                    head_gain=paired(arrays["plain"][:,:,:,0]-arrays["old"][:,:,:,0]),
                    goal=true[:,:,:,2].mean((0,1)).tolist())
    return dict(practice_commands=np.mean([sum(v[0] for v in r["practice"]) for r in data]),
                peak=np.mean([np.max(r["learn"],axis=1) for r in data],axis=0).tolist(),
                setup=sum(r["seconds"] for r in data),
                results={k:report(k) for k in data[0]["arms"]})

if __name__=="__main__":
    rows=[json.loads(l) for j in range(4) for l in open(f"scan{j}.jsonl")]
    assert [x["i"] for x in rows]==list(range(32))
    print(json.dumps(summary(rows),separators=(",",":")))
