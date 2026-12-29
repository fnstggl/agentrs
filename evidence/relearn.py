"""Exploratory chronological transfer check. No query grades at prediction time."""
import json,sys
from pathlib import Path
import numpy as np
from summarize import paired

def load(pattern):
    return [json.loads(l) for f in sorted(Path("evidence").glob(pattern)) for l in f.read_text().splitlines()]


def dataset(panels):
    a=[q for b in panels for q in b['rows']]
    return np.array([r['features'] for r in a]),np.array([r['loss'] for r in a])+.003*np.arange(9)


def rule(x,c):
    # Stop or use an entire later block. Learn expected cost differences
    # from the current diagnostics only. At the next step decide again.
    u=np.log(np.maximum(x,1e-5))
    mu=u.mean((0,1))
    sd=u.std((0,1)).clip(.1)
    encode=lambda s:np.clip((np.log(np.maximum(s,1e-5))-mu)/sd,-4,4)
    vec=encode(x)
    def predict(row):
        for j,obs in enumerate(row):
            z=encode(obs)
            d=((vec[:,j]-z)**2).mean(1)
            weights=np.exp(-.5*d)
            # Heavy tails motivate relative pricing. Zero if stopping is
            # cheaper than every fixed future horizon under this estimate.
            rel=np.log(c[:,j:]+.001)-np.log(c[:,j:j+1]+.001)
            if (weights@rel).min()>=0:
                return j
        return 8
    return predict


def main():
    old=load('stop_train_?.jsonl')
    new=load('offspring_?.jsonl')
    assert [q['i'] for q in new]==list(range(12))
    out=[]
    for i in range(4,12):
        x,c=dataset(new[:i])
        old_x,old_c=dataset(old)
        # Rotate the equally long subset through the old archive.
        j=(i*19+np.arange(len(c)))%len(old_c)
        sources={'old':rule(old_x[j],old_c[j]),'current':rule(x,c)}
        plans={'fixed':int(c.mean(0).argmin()),'two':2}
        # The decision sees only a prefix ending at the current step.
        actions=[]
        for q in new[i]['rows']:
            a={k:f(q['features']) for k,f in sources.items()}
            actions.append({**a,**plans})
        _,cost=dataset([new[i]])
        for q,a in enumerate(actions):
            a['oracle']=int(cost[q].argmin())
            out.append(dict(i=i,actions=a,prices={k:float(cost[q,n]) for k,n in a.items()}))
    z={k:np.array([q['prices'][k] for q in out]) for k in out[0]['prices']}
    return dict(means={k:float(v.mean()) for k,v in z.items()},
                deltas={k:paired((v-z['current']).reshape(8,4).mean(1)) for k,v in z.items()},rows=out)


if __name__=='__main__':
    print(json.dumps(main(),indent=2))
