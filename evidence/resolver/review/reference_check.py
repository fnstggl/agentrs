"""Synthetic posterior and executable checks, independent of any installation file."""
from itertools import product
from random import Random
from math import log2
import json
import numpy as np
from aliases.review.reference import Machine,sha,check
from resolver import population as P, info, host
from lab import resolver as vm
if __package__:
    from . import uncertainty as limits
else:
    import uncertainty as limits


def outcome(word,support,last):
    slots=[i for i,q in enumerate(word) if q//2 in support]
    if not slots:
        return 0
    pos=slots[0]
    if last:
        pos=max(i for i in slots if word[i]//2==word[pos]//2)
    return word[pos]%2


def matrix(words):
    return np.asarray([[q[0]%2 if q else 0]+[outcome(q,s,b) for b in (False,True)
                       for s in limits.SETS] for q in words],np.int64)


def direct(words,y):
    # Remove deterministic empties, keeping this fixture's tensor within int64.
    informative=[i for i,w in enumerate(words) if w]
    check(len(informative)<=8 and all(w or t==y[0] for w,t in zip(words,y)),'fixture')
    agree=matrix(words)[informative]==(np.asarray(y)[informative,None]^y[0])
    base=3**len(informative)
    counts=np.zeros((241,241),np.int64)
    valid=np.all(agree,axis=0)
    counts[0,0]=int(valid[0])*2*base*120**3*3
    counts[1:121,1:121]=np.diag(valid[1:121]*base*120**2*3)
    split=[]
    for j in (1,121):
        index=slice(j,j+120)
        tensor=np.ones((120,120,120),np.int64)
        for h in agree[:,index].astype(np.int64):
            tensor*=h[:,None,None]+h[None,:,None]+h[None,None,:]
        # Draw one of the three installed paths twice independently.
        counts[index,index]+=np.diag(tensor.sum(axis=(1,2)))+2*tensor.sum(axis=2)
        split.append(int(tensor.sum()))
    whole=counts.sum()
    masses=[int(valid[0])*2*base*120**3,int(sum(valid[1:121]))*base*120**2,*split]
    check(whole==3*sum(masses),'pair normalization')
    return counts/whole,np.asarray(masses)/sum(masses),sum(masses)/(5*base*120**3)


def posterior_cases():
    q=[[],[1],[0,1],[1,0],[3],[4,3],[6,7]]
    t=[1,0,1,0,1,0,1]
    records=[]
    for x,y in [([[]],[0]),(q,t),([[],[0,1],[2,3],[4,5]],[0,1,1,1]),([[]]*25+q,[1]*25+t)]:
        raw=matrix(x)
        check(np.array_equal(raw,P.votes(x)),'first/last')
        pair,laws,evidence=direct(x,y)
        mean,second,info0=P.posterior(raw,np.array(y)^y[0])
        err=max(abs(evidence-info0['evidence']),abs(pair-second).max(),abs(laws-info0['mass']).max(),
                abs(pair.sum(1)-mean).max())
        check(err<1e-12,'ordered posterior')
        row=dict(n=len(x),laws=laws.tolist(),observed_evidence=evidence)
        if len(x)<32:
            words=info.menu(len(x))
            h=matrix(words)
            prob=h@pair.sum(1)
            # Disagreement between two independent draws from one hidden installation.
            split=4.5*((h@pair)*(1-h)).sum(1)
            def entropy(p):
                return -sum(z*log2(z) for z in (p,1-p) if z>0)
            gain=[entropy(p)-q*entropy(1/3) for p,q in zip(prob,split)]
            winner=min(range(len(gain)),key=lambda i:(-round(gain[i],12),i))
            word,event=info.design(x,y)
            check(word==words[winner] and event['top']==winner,'acquisition choice')
            check(abs((1-prob if y[0] else prob)-event['forecasts']).max()<1e-10 and
                  abs(split-event['divided']).max()<1e-10 and
                  abs(gain[winner]-event['gain'])<1e-10,'acquisition arithmetic')
            row.update(checked=len(words),choice=winner)
        records.append(row)
    return records


def exact_graphs():
    gen=Random(831)
    words=[list(w) for n in range(4) for w in product(range(20),repeat=n)]
    words.extend([[gen.randrange(20) for _ in range(gen.randrange(12,19))] for _ in range(256)])
    fixtures=[[[0,1,2],[3,4,5],[6,7,8]],[[1,3,5],[1,3,5],[0,1,9]]]
    result=[]
    for supports in fixtures:
        for law in ('Plain','Solo','Choose','Revise'):
            paths=[['Plain',[]]]*6 if law=='Plain' else (
                  [['Choose',supports[0]]]*6 if law=='Solo' else [[law,s] for s in supports]*2)
            graph=vm.build(paths).dump()
            reader=Machine(graph.encode())
            check(reader.cost['cells']<=24 and reader.cost['nodes']<=240,'resource limits')
            truth=[sum(outcome(w,range(10) if k=='Plain' else s,k=='Revise') for k,s in paths)
                   for w in words]
            state=np.tile(reader.initial,(len(words),1))
            answers=np.zeros(len(words),dtype=np.int64)
            lengths=np.asarray(list(map(len,words)))
            for i in range(max(lengths)+1):
                tokens=np.asarray([w[i] if i<len(w) else 20 for w in words])
                state,replies,_=reader.tick(state,tokens)
                answers[lengths==i]=replies[lengths==i]
            check(answers.tolist()==truth==vm.execute(graph,words).tolist(),'D01 terminals')
            for flip in (0,1):
                visible=6-answers if flip else answers
                site=dict(law='Flip' if flip and law=='Plain' else law,sets=supports,reverse=flip)
                check(all(2*host.target(site,w)==a and abs(6-2*a)>=2
                          for w,a in zip(words,visible)),'reference')
                check(all(vm.refit(words[:n],[flip]+[1-flip]*(n-1))==flip for n in (1,16,32)),
                      'empty head')
            result.append(dict(law=law,sha=sha(graph.encode()),**reader.cost))
    return dict(words=len(words),graphs=result)


def run():
    gap=max(abs(P.gram_value(3,3,k,same)-float(limits.overlap(k,not same)))
            for same,k in product((False,True),range(4)))
    check(gap<1e-14,'random goal Gram')
    return dict(gram_checks=8,posterior=posterior_cases(),**exact_graphs())


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
