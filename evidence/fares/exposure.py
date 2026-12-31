"""Examiner checks with final bills only. No time, route, or length in the head."""
import numpy as np
from . import host,port,grade
from .compile import emit
from .records import archive,measure,digest,canonical,require


def upper(z,y):
    # Each feature value admits one optimal integer amount under capped error.
    # Piecewise linear loss reaches a minimum at an integer breakpoint.
    scores=[]
    for t in np.unique(z):
        target=y[z==t]
        loss=grade.loss(np.arange(-16,17)[:,None],target).sum(1)
        scores.append([int(t),int(loss.argmin())-16,int(loss.min())])
    return dict(cost=scores,points=2048-sum(row[2]for row in scores))


def witnesses(g):
    a,b=[host.device(g,k)[0] for k in ('Issue','Extend')]
    i,j=a[2][0][:2]
    k=a[2][1][0]
    w=[[4*i+3,4*q]+[3]*6 for q in (j,k)]
    question=[4*i+3]+[4*i+1]*7
    require(all(host.answer((a,1),x)==host.answer((b,1),x)for x in port.OPEN),'opening')
    for spec in (a,b):
        require(grade.totals(emit(spec)['raw'],w).tolist()==[7,8],'binding')
    require([grade.totals(emit(s)['raw'],[question]).item()for s in (a,b)]==[4,1],'memory')
    return dict(orders=w,question=question)


def trial(g,k):
    d=host.device(g,k)
    v,c=measure(emit,d[0])
    goals=host.goals(g,k)
    z=np.hstack([grade.totals(v['raw'],x)for x,_ in goals])
    y=np.hstack([b for _,b in goals])
    old=np.hstack([np.full(len(x),len(x[0]))for x,_ in goals])
    require(np.array_equal(z*d[1],y),'reference')
    points=int(np.sum(4-grade.loss(old*d[1],y)))
    return dict(g=g,k=k,body=v,compile=c,sign=d[1],goals=digest(canonical(goals)),
                pair=witnesses(g),truth=2048,wrong=int(np.sum(4-grade.loss(y+4,y))),
                old=points,free=upper(old,y))


def unit(g,k):
    z,c=measure(trial,g,k)
    return dict(z,cost=c)


if __name__=='__main__':
    archive('exposure',unit)
