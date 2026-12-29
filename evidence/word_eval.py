"""Fresh task evaluation. None of the unobserved queries go into planning."""
import json
import numpy as np
from word_agent import interact,deploy
from word_mine import memory,library
from word_world import make


def suite(run,seed):
    rng=np.random.default_rng(seed)
    def word(n):
        return tuple(rng.integers(4,size=n).tolist())
    test=[word(14) for _ in range(96)]
    # A compulsory prefix and 6 possible continuations to attain the requested
    # final lamp. Avoid impossible targets only by reporting a separate ceiling.
    options=[]
    for _ in range(16):
        start=word(9)
        options.extend(start+word(5) for j in range(6))
    goals=rng.integers(4,size=len(options)//6)
    queries=np.array(test+options)
    outputs=np.array([run(tuple(w))[-1] for w in queries])
    independent=[word(8) for _ in range(4)]
    fresh=[(w,run(w)) for w in independent]
    return queries,outputs,goals,fresh


def grade(p,s):
    queries,y,goals,_=s
    pred=p(queries)
    hits=(pred[:96]==y[:96]).mean()
    plan=(pred[96:].reshape(-1,6)==goals[:,None]).argmax(1)
    realized=y[96:].reshape(-1,6)[np.arange(len(goals)),plan]
    return float(hits),float((realized==goals).mean())


def test(lib,run,seed,mode,weight,s,steps=3):
    t,r=interact(lib,run,seed,mode,weight,steps)
    scores=[]
    for j,row in enumerate(r):
        idx=row["idx"]
        p=deploy(lib,idx,t[:j+1])
        a,h=grade(p,s)
        scores.append([a,h,idx,int(lib[2][idx]) if idx>=0 else 0,row["alive"]])
    return t,scores


def history(seed,n):
    return memory([make("single",seed+i) for i in range(n)],seed+1200)


if __name__=="__main__":
    bank,logs=history(5200,32)
    lib=library(bank)
    for domain in ("pair","coupled","queue"):
        rows=[]
        for i in range(16):
            run=make(domain,6200+i)
            suite0=suite(run,8000+i)
            out=[]
            for mode,w in (("live",.5),("blind",.5),("random",0.),("live",0.),("live",1.)):
                t,r=test(lib,run,3200+i,mode,w,suite0)
                out.append([r[0][0],r[-1][0],r[-1][1],float(r[-1][2]>=0),
                            grade(deploy(lib,-1,t),suite0)[0]])
            rows.append(out)
        print(domain,np.mean(rows,0))
