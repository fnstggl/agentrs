"""Counterfactual audit of a frozen C05 model. Development only.
Hold the public start and first press constant. Change which setting moves.
Both possible drivers and all six cyclic permutations appear equally often.
"""
import json
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
from .cost import Meter
from .schema import Step,Decision,require
from .reader import Reader
from .worlds.pairs import twins,motion
from .worlds.bench import press,READ,STOP,Console
from .deploy import Challenge
from .rollout import choice
from .oracle import support
from .core import zero
from .judge import grade


def actual(box,first,second):
    reader=Reader()
    v=box.reset()
    reader.begin(v)
    cost=0
    for a in (first,second):
        d=Decision(a,((.5,),)*len(v.legal))
        post,fee=box.step(a)
        reader.update(Step(v,d,post,fee,not post.legal))
        v=post
        cost+=fee
    table=reader.export(v)
    box.commit(table)
    score=grade(table,box.cases())
    return score,score-cost/1000


def crossed(w,seed,n=32):
    starts=[]
    follow=[]
    jobs=[]
    m=Meter()
    for i in range(n):
        pair=twins(300000000+seed*100+i,hidden=False)
        starts.append(Console(pair[0],2).reset())
        jobs.append((pair,support(pair)))
    _,h,p,d,_=choice(w,starts,zero(n),None)
    idx=np.argmax(p[:,:6],1)
    for i,(pair,domain) in enumerate(jobs):
        for a in range(6):
            wiring=motion(tuple((k+a)%6 for k in range(6)))
            b=Console(replace(pair[0],movement=wiring),2)
            require(b.reset()==starts[i])
            follow.append(b.step(press(int(idx[i])))[0])
    # This forced press is the top press even in worlds where the original
    # policy would have stopped. Report the original press rate as well.
    prev=np.eye(9,dtype=np.float32)[idx.repeat(6)]
    _,_,_,actions,_=choice(w,follow,h.repeat(6,0),prev)
    m.add('verification',calls=7*n,steps=6*n,fees=30*n)
    records=[]
    scores=[]
    for i,(pair,domain) in enumerate(jobs):
        first=press(int(idx[i]))
        for a in range(6):
            wiring=motion(tuple((k+a)%6 for k in range(6)))
            boards=[Challenge(replace(q,movement=wiring),domain,2) for q in pair]
            sample=[]
            for b in boards:
                require(b.reset()==starts[i])
                v,c=b.step(first)
                require(v==follow[i*6+a])
                sample.append(b.step(READ)[0])
            valuable=sample[0]!=sample[1]
            m.add('verification',steps=4,fees=70,readings=2)
            chosen=actions[i*6+a].command
            # Rotate the buyer's reply one place. The reader still gets the true one.
            shifted=actions[i*6+(a+1)%6].command
            records.append([valuable,chosen==READ,chosen==STOP,chosen!=shifted])
            row=[]
            for act in (chosen,shifted,READ,READ if valuable else STOP):
                outcomes=[actual(b,first,act) for b in boards]
                row.append(np.mean(outcomes,axis=0))
                m.add('verification',steps=4,fits=2,readings=2*int(act==READ),
                      resets=2*int(act[0]==3),fees=round(2000*(row[-1][0]-row[-1][1])))
            scores.append(row)
    valuable,read,stop,diff=np.array(records).T
    require(valuable.sum()==2*n)
    results=np.mean(scores,axis=0)
    np.testing.assert_allclose(results[-2:],[[2/3,2/3-.035],[2/3,2/3-.015]],atol=1e-8)
    m.tick('verification')
    return dict(seed=seed,starts=n,original_press=float(np.mean([a.command[0]==0 for a in d])),
                read_if_useful=float(read[valuable].mean()),read_if_useless=float(read[~valuable].mean()),
                stop_if_useless=float(stop[~valuable].mean()),changed=float(diff.mean()),
                quality_net=dict(zip(('actor','shifted','always','selective'),results.tolist())),
                bill=asdict(m.bill()))


if __name__=='__main__':
    import sys
    for i in range(int(sys.argv[2]),int(sys.argv[3])):
        with np.load(Path(sys.argv[1])/f'policy_{i}_0_10000.npz',allow_pickle=False) as f:
            print(json.dumps(crossed(dict(f),i),separators=(',',':')),flush=True)
