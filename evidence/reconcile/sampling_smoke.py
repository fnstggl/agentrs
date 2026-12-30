"""Unrelated synthetic smoke check. Never read a development case or held score."""
import json
import numpy as np
if __package__:
    from . import sampling as s
else:
    import sampling as s


def generate(seed,kind):
    rng = np.random.default_rng(seed)
    p,q = rng.permutation(9),rng.permutation(9)
    if kind == 'installed':
        p = np.arange(9)
    def signal(a):
        if kind == 'range':
            return np.abs(a[:,1,p]-a[:,2,q])
        if kind == 'peak':
            return np.maximum(a[:,1,p],a[:,0,q])
        return a[:,1,p]
    n = 46+512
    raw = rng.integers(4,size=(n,4,9))
    unrelated = rng.integers(4,size=(n,4,9))
    substituted = rng.integers(4,size=(n,4,9))
    match = rng.integers(2,size=(n,1))
    linked = np.where(match,signal(raw),signal(unrelated))
    raw[:,3] = np.where(rng.integers(5,size=(n,9))<3,linked,signal(substituted))
    x = np.concatenate([np.zeros((1,4,9),int),np.full((1,4,9),3,int),raw[:46]])
    flip = rng.integers(2)
    y = [1,0]+match[:46,0].tolist()
    paid = [(i,int(v^flip)) for i,v in enumerate(y[:32])]
    law = 'direct' if kind == 'installed' else kind
    true = [law,p.tolist(),[] if law == 'direct' else q.tolist()]
    return x,paid,raw[46:],match[46:,0],true


def main():
    for i,kind in enumerate(('installed','direct','range','peak')):
        x,paid,test,y,true = generate(9316001+i,kind)
        reference = s.predict(dict(support=[[true,1.]]),test)
        for n in (16,32):
            spec,data,bill = s.estimate(x,paid[:n])
            vote = s.predict(data,test)
            single = s.predict(dict(support=[[spec,1.]]),test)
            count = lambda p: int(np.sum((p>=.5)==y))
            line = dict(kind=kind,n=n,law=spec[0],match=list(spec)==true,ref=count(reference),
                        single=count(single),vote=count(vote),unique=bill['unique'],
                        cpu=round(bill['cpu_sampler']+bill['cpu_projection'],5),
                        dp_edges=sum(d['dp_edges'] for d in bill['parts'].values()),
                        weight=round(bill['largest_weight'],6))
            print(json.dumps(line,sort_keys=True),flush=True)


if __name__ == '__main__':
    main()
