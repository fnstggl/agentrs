"""Pre-training, internal bench screen. No grader targets supplied to induction."""
import json
from hashlib import sha256
from random import Random
from time import process_time
import numpy as np
from lab.bench import condition,query,probabilities,select,FEED,masks_to_graph,evaluate,ALL
from lab.graph import Program,check
from lab.equipment import emit
from work.route import canonical,digest
from .host import trial,world,outcomes,goals

KINDS=('return','spend','keep','flip')
POLICIES=('blind','local','shared')


def public_design():
    rng=Random(8857)
    def mask(p):
        return sum((rng.random()<p)<<j for j in range(8))
    return [[mask(.72),256+rng.randrange(5),261+mask(.35),256+rng.randrange(5),
             261+mask(.35),256+rng.randrange(5)] for _ in range(128)]


def gather(ask,policy):
    data=[]
    log=[]
    for j in range(32):
        if j<8:
            a=[j%5,255*(j%2),1]
        else:
            z=condition(data,policy!='local')
            a=query(z,j-8,policy)
            pred=probabilities(z)[a[0],a[1]].tolist()
            log.append([a,pred,digest(canonical(data))])
        reply=ask(*a)
        check(len(reply)==2 and all(type(z) is int and z in (0,1) for z in reply))
        data.append([a,reply])
    return data,log


def fit(code,data):
    vm=Program.load(code)
    hits=[[0,0],[0,0]]
    for key,labels in data:
        bits=vm.run(trial(*key))
        for b,y in zip((bits[1],bits[3]),labels,strict=True):
            hits[b][y]+=1
    return [int(b>a) for a,b in hits]


def grade(code,data,words,truth):
    vm=Program.load(code)
    head=fit(code,data)
    packed=sum(head[vm.run(w)[-1]]<<i for i,w in enumerate(words))
    return [sha256(code.encode()).hexdigest(),head,packed,len(words)-(packed^truth).bit_count()]


def measure(seed,kind,policy):
    t=process_time()
    law=world(seed,kind)
    words=goals(seed)
    gold=sum(outcomes(law,w)[-1]<<i for i,w in enumerate(words))
    data,pre=gather(lambda *a:outcomes(law,trial(*a)),policy)
    design=public_design()
    trees={'start':[*map(int,FEED),0]}
    support={}
    for n in (16,32):
        for name,shared in [('independent',False),('joint',True)]:
            state=condition(data[:n],shared)
            spec,options,risk=select(state,design)
            trees[name+str(n)]=spec
            if n==16 and shared:
                trees['first']=options[0].tolist()
            support[name+str(n)]=[int(state[0]),int(np.count_nonzero(state[1])),
                    len(np.unique(options,axis=0))]
    codes={k:emit(*masks_to_graph(v)) for k,v in trees.items()}
    codes['privileged']=emit(*law[:2])
    results={}
    for n in (16,32):
        scores={k:grade(v,data[:n],words,gold) for k,v in codes.items() if n==32 or not k.endswith('32')}
        check(scores['privileged'][-1]==128)
        majority=int(sum(sum(y) for a,y in data[:n])>n)
        results[n]=dict(fit=scores,majority=gold.bit_count() if majority else 128-gold.bit_count())
    for k,item in results[16]['fit'].items():
        check(item[0]==results[32]['fit'][k][0])
    return dict(seed=seed,kind=kind,policy=policy,rows=data,forecast=pre,trees=trees,gold=gold,
                price=448,support=support,results=results,cpu=process_time()-t)


if __name__=='__main__':
    for h in range(2):
        for k in KINDS:
            for j in POLICIES:
                print(canonical(measure(h,k,j)).decode(),flush=True)
