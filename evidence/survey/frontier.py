"""Exercise the two independently derived exact designs on over-price clones."""
from lab.traverse import build,execute
from .host import install,device
from .records import read,archive,canonical,digest,measure,require
from .port import model,prices
from .grade import grade_one
from .review.survey_bounds import exercise
import numpy as np


def trial(ask,adaptive):
    x,y=[],[]
    def submit(word):
        u,t=word
        w=[u,*t]
        x.append(w)
        y.append(ask(w))
        return tuple(y[-1])
    (kind,z),s=exercise(submit,adaptive)
    if kind=='Key':
        spec=model('key',direction=z)
    elif kind=='Flat':
        spec=model('flat')
    else:
        spec=model(kind.lower(),field=list(z))
    return dict(x=x,y=y,sha=digest(canonical([x,y])),sign=s,spec=spec)


def unit(g,k,goal):
    t=dict(g=g,k=k)
    for adaptive,n in [(True,51),(False,98)]:
        answer=device(install(g,k),limit=n)
        d,cost=measure(trial,answer,adaptive)
        require(len(d['x'])==n,'count')
        raw,e=measure(lambda:build(**d['spec']).dump())
        train,a=measure(execute,raw,d['x'])
        z,b=measure(execute,raw,goal['x'])
        score,c=measure(grade_one,train,z,d['y'],np.asarray(goal['y']),True)
        require(score['hits']==3072 and score['paid_wrong']==score['inverse']==0,'complete')
        t[str(n)]=dict(d,score=score,raw=raw,artifact=digest(raw.encode()),prices=prices(n),
                      costs=dict(trial=cost,emit=e,paid=a,fresh=b,score=c))
    return t


if __name__=='__main__':
    goals=read('goals')
    archive('frontier',lambda g,k:unit(g,k,goals[g,k]))
