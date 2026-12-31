"""Withdraw the direction or switch table and test a reversible coding change."""
from copy import deepcopy
import json
import numpy as np
from lab.graph import Program
from .compile import emit
from .records import read,archive,total,digest,measure,require
from .review.read_alias import witness
from . import grade,host


def intervene(s,name):
    require(name in ('original','cut','sham','restored'),'arm')
    a=deepcopy(s)
    m=s[0]
    if m<2 or name in ('original','restored'):
        return emit(a)
    if name=='cut':
        a[m][:]=[0]*12
        return emit(a)
    v=emit(s)
    obj=json.loads(v['raw'])
    z=obj['nodes']
    col=5 if m==2 else 9
    require(z[col][:2]==['gather',0] and len(z[col][2])==117,'table')
    z[col][2]=[1-q for q in z[col][2]]
    if m==2:
        require(z[6]==['compare',5,3] and z[2]==['constant',0],'side')
        z[6][2]=2
    else:
        require(z[11]==['gather',10,[0,1,0]],'toggle')
        z[11][2]=[1,0,1]
    raw=Program(obj).dump()
    return dict(v,raw=raw,sha=digest(raw.encode()),bytes=len(raw),coding='inverted')


def collide(before,after):
    a,b=[np.frombuffer(bytes.fromhex(z),'<i2').astype(int)+1 for z in (before,after)]
    counts=np.bincount(3*b+a,minlength=9).reshape(3,3)
    # Same feature after the intervention but different before.
    return int(((counts.sum(1)**2).sum()-(counts**2).sum())//2)


def unit(t,r):
    g,k=t['g'],t['k']
    require(t['sha']==r['sha'],'link')
    v=r['arms']['beam']
    goals=host.goals(g,k)
    out={}
    for name in ('original','cut','sham','restored'):
        u,c=measure(intervene,v['s'],name)
        if name in ('original','restored'):
            require(u['raw']==v['raw'],'restore')
        require(all(u[j]==v[j] for j in ('charge','cells','nodes','bytes')),'layout')
        bills=total(v['cost'],c)
        scores={n:grade.one(t,dict(u,cost=bills),n,goals) for n in (16,32)}
        if name in ('sham','restored'):
            for n,row in scores.items():
                ref=out['original']['scores'][n]
                require(all(row[j]==ref[j] for j in ('features','head','q','ok')),'equality')
        out[name]=dict(body=u,charge=bills,scores=scores)
    w=witness(v['s'],out['cut']['body']['s'])
    lost=collide(*[out[m]['scores'][16]['features']for m in ('original','cut')])
    if w:
        for i in ('cut','sham','restored'):
            q=[grade.counts(out[m]['body']['raw'],[w])[0,-1]for m in ('original',i)]
            require((q[0]!=q[1])==(i=='cut'),'witness')
    return dict(g=g,k=k,sha=t['sha'],witness=w,lost=lost,arms=out)


if __name__=='__main__':
    t,r=[read(m+'-rival') for m in ('buy','beam')]
    archive('cuts',lambda g,k:unit(t[g,k],r[g,k]))
