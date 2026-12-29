"""D06. Price structural decisions by predicted terminal accuracy after fresh fitting.
Simulation reads only query inputs, generated candidate forecasts and probabilities.
"""
import json
from math import isclose,exp
from random import Random
from .graph import check,index
from .export import transitions,compile_table
from .posterior import predict


def geometry(c):
    return json.dumps(transitions(c['graph']),separators=(',',':'))


def refit(frozen,records,m):
    t=transitions(json.loads(frozen))
    counts=[[0]*4 for _ in t]
    n=0
    for w,y in records:
        check(len(w)+1==len(y))
        s=0
        for j,symbol in enumerate(y):
            if j:
                s=t[s][index(w[j-1],4)]
            counts[s][index(symbol,4)]+=1
            n+=1
    check(n>0)
    labels=[max(range(4),key=row.__getitem__) for row in counts]
    program=compile_table(t,labels)
    m.add('deployment',calls=1,fits=1,simulations=n,stored=len(program.dump()))
    return dict(graph=t,labels=labels)


def forecast(c,words,m):
    p=compile_table(c['graph'],c['labels'])
    out=[]
    for w in words:
        out.append(tuple(p.run([index(u,4) for u in w]+[0])))
    m.add('deployment',calls=len(words),simulations=sum(len(w)+1 for w in words))
    return out


def choose(candidates,masses,fit_words,questions,m,seed):
    check(len(candidates)==len(masses)>0 and all(p>=0 for p in masses)
          and isclose(sum(masses),1.,abs_tol=1e-9) and len(fit_words)>0 and len(questions)>0)
    frozen=list(map(geometry,candidates))
    pred=[forecast(c,questions,m) for c in candidates]
    expected=[0.]*len(frozen)
    agreement=expected.copy()
    def quality(x,y):
        return sum(u[-1]==v[-1] for u,v in zip(x,y))/len(questions)
    for j,(c,p) in enumerate(zip(candidates,masses)):
        training=list(zip(fit_words,forecast(c,fit_words,m)))
        for i,g in enumerate(frozen):
            after=refit(g,training,m)
            expected[i]+=p*quality(forecast(after,questions,m),pred[j])
            agreement[i]+=p*quality(pred[i],pred[j])
    rng=Random(seed)
    def choice(scores):
        i=max(range(len(frozen)),key=scores.__getitem__)
        return dict(index=i,geometry=frozen[i],scores=scores)
    return dict(simulation=choice(expected),agreement=choice(agreement),
                random=choice([rng.random() for _ in frozen]))


def cross(candidates,a,b,questions,m,seed):
    """Both directions. Within selection, calibrate on the first half,
    then measure likelihood on later examples. Fit labels from scratch
    on the opposite block after choices are irrevocable.
    """
    results=[]
    for select,fit in ((a,b),(b,a)):
        n=len(select)//2
        check(n>0 and len(fit)>0)
        options=[refit(geometry(c),select[:n],m) for c in candidates]
        scores=[]
        for c in options:
            predictions=forecast(c,[w for w,_ in select[n:]],m)
            wrong=0
            for p,(_,y) in zip(predictions,select[n:]):
                check(len(p)==len(y))
                wrong+=sum(u!=v for u,v in zip(p,y))
            scores.append(-wrong)
        mass=[exp(x-max(scores)) for x in scores]
        z=sum(mass)
        plans=choose(options,[x/z for x in mass],[w for w,_ in fit],questions,m,seed)
        for plan in plans.values():
            c=refit(plan['geometry'],fit,m)
            check(geometry(c)==plan['geometry'])
            plan['fresh']=c
        results.append(plans)
    return results
