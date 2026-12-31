"""Reopening, effective arrival and a switch that disables all delayed reads."""
import json
import numpy as np
from lab.graph import Program
from .records import (read,archive,require,measure,digest,canonical,total,FIRST)
from . import grade,host,joint,port
from .compile import emit
from .fit import package
from .review import rival


def prefix(t,n,kind):
    x,y=t['x'][:n],t['y'][:n]
    if kind=='repeat':
        x,y=x[:16]+x[:n-16],y[:16]+y[:n-16]
    elif kind in ('empty','suppress'):
        j=16 if kind=='empty' else 24
        x,y=x[:j]+[x[0]]*(n-j),y[:j]+[y[0]]*(n-j)
    port.check(x,y)
    return dict(t,x=x,y=y,sha=digest(canonical([x,y])))


def solve(t,method):
    x,y=t['x'],t['y']
    if method=='conventional':
        return rival.solve(x,y)
    a=joint.candidates(x,y)
    return joint.decide(t['g']-FIRST,'learned',a)


def fit(t,m):
    (s,w),c=measure(solve,t,m)
    return package(s,w,c,t['sha'])


def change(v,kind):
    k,rows=v['spec']
    if kind=='restore':
        return emit(v['spec'])
    if kind=='sham':
        return emit([k,rows[1:]+rows[:1]] if k else v['spec'])
    u=json.loads(v['raw'])
    cuts=[]
    for j,row in enumerate(u['nodes']):
        if row[0]=='select' and u['nodes'][row[2]][0]=='read':
            cuts.append(j)
            row[2]=row[3]
    require(len(cuts)==6*k,'membership')
    raw=Program(u).dump()
    return dict(v,cuts=cuts,raw=raw,sha=digest(raw.encode()),bytes=len(raw))


def intervene(v,kind):
    z,b=measure(change,v,kind)
    return dict(z,cost=total(v['cost'],b))


def first_error(t,v,c):
    pre=np.roll(grade.endpoints(v['raw'],t['x']),c,axis=1)
    bad=np.flatnonzero((pre!=t['y']).any(1))
    if not len(bad):
        return None
    i=int(bad[0])
    return dict(order=i+1,word=t['x'][i],forecast=pre[i].tolist(),actual=t['y'][i])


def unit(t):
    g,k=t['g'],t['k']
    goal=host.goals(t['installation'],k)
    frozen=fit(prefix(t,16,'new'),'learned')
    entries={'frozen':frozen}
    for kind in ('cut','sham','restore'):
        entries[kind]=intervene(frozen,kind)
    require(entries['restore']['raw']==frozen['raw'],'restored')
    decisions={}
    for n in (16,24,32):
        calls={}
        for m in ('frozen','cut','sham','restore','reopen','repeat','empty','suppress',
                  'conventional','audit'):
            if (n==16 and m not in entries) or (n==24 and m not in ('frozen','reopen','repeat','empty')):
                continue
            tape=prefix(t,n,m)
            if m in entries:
                v=entries[m]
                key=m
            else:
                v=fit(tape,m)
                key=m+str(n)
                entries[key]=v
            results=grade.one(tape,v,n,goal)
            calls[m]=dict(key=key,result=results)
        if n!=24:
            for m in ('sham','restore'):
                require(calls[m]['result']['prediction']==calls['frozen']['result']['prediction'],
                        'symmetry')
        decisions[n]=calls
    require(entries['reopen32']['raw']==entries['audit32']['raw'] and
            entries['reopen32']['work']==entries['audit32']['work'],'identical restart')
    c=decisions[16]['frozen']['result']['head']
    err=first_error(t,frozen,c)
    probes=[[1,1,255],[2,2,255]]
    pulse={m:np.roll(grade.endpoints(entries[m]['raw'],probes),c,axis=1).tolist()
           for m in ('frozen','sham','cut')}
    return dict(g=g,k=k,installation=t['installation'],sha=t['sha'],entries=entries,
                decisions=decisions,first=err,pulse=pulse)


if __name__=='__main__':
    tapes=read('buy-late')
    archive('late',lambda g,k:unit(tapes[g,k]))
