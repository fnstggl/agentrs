"""Fresh artificial worlds, testing the 16-key diagnosis alone."""
import json
import math
from random import Random
from itertools import permutations


def forecasts(script,promote):
    rows=[0]*6
    out=0
    for a,b in script:
        u=1<<a
        hit=bool(rows[b]&u)
        out=2*out+hit
        if hit:
            if not promote:
                continue
            for i in range(6):
                rows[i]&=~u
        post=rows[b]|1<<b
        for i in range(6):
            if i==a or rows[i]&u:
                rows[i]|=post
    return out


def goal(r):
    x=[]
    for _ in range(36):
        token=r.randrange(30)
        lag=r.randint(1,8)
        if r.randrange(5)==0 and lag<=len(x):
            token=x[-lag]
        x.append(token)
    return x


def sample(n=16384,seed=819946378):
    r=Random(seed)
    different=[0,0]
    edges=list(permutations(range(6),2))
    for _ in range(n):
        mapping=edges.copy()
        r.shuffle(mapping)
        unseen=mapping[16:]
        r.shuffle(unseen)
        word=goal(r)
        a=[mapping[j] for j in word]
        b=[mapping[j] if j<16 else unseen[j-16] for j in word]
        for i in range(2):
            different[i]+=(forecasts(a,i)^forecasts(b,i)).bit_count()
    margin=math.sqrt(math.log(40)/(2*n))
    out={}
    for case,k in zip(('Protect','Promote'),different):
        d=k/(36*n)
        out[case]=dict(disagreements=k,mean=d,score_upper_95=min(1,1-(d-margin)/2))
    return dict(worlds=n,seed=seed,simultaneous_one_sided_margin=margin,cases=out)


if __name__=='__main__':
    print(json.dumps(sample(),sort_keys=True,separators=(',',':')))
