"""Revert synthesized geometry, remove focus, and change internal coordinates."""
import json
from lab.graph import Program
from . import grade,host
from .compile import emit
from .records import require,measure,total,read,archive,digest
from .review.read_focus import separate


def intervene(v,name):
    s=v['s']
    if name=='revert':
        return emit(v['work']['base'])
    if name=='anchor':
        return emit(v['work']['anchor'])
    if name=='memory':
        return emit([s[0],0,s[2]])
    require(name in ('original','sham','restored'),'kind')
    a=emit(s)
    if name=='sham':
        obj=json.loads(a['raw'])
        ids=[]
        for i,row in enumerate(obj['nodes']):
            if row[0]=='gather' and len(row[2])==256 and row[1]==0:
                row[2]=[15-u for u in row[2]]
                ids.append(i)
        changed=[]
        for i,row in enumerate(obj['nodes']):
            if row[0]=='gather' and row[1] in ids:
                require(len(row[2])==16,'coordinate')
                row[2].reverse()
                changed.append(i)
        require(ids and changed,'sham')
        raw=Program(obj).dump()
        a.update(raw=raw,sha=digest(raw.encode()),bytes=len(raw),coordinates=ids,consumers=changed)
    return a


def unit(t,r):
    g,k=t['g'],t['k']
    require(t['sha']==r['sha'],'pair')
    v=r['arms']['protected']
    goals=host.goals(g,k)
    out={}
    for m in ('original','revert','anchor','memory','sham','restored'):
        u,c=measure(intervene,v,m)
        if m in ('original','restored'):
            require(u['raw']==v['raw'],'restore')
        if m=='sham':
            require(u['raw']!=v['raw'] and all(u[j]==v[j]for j in ('charge','bytes','cells','nodes')),
                    'coding')
        charge=total(c,v['cost'])
        scores={n:grade.one(t,dict(u,cost=charge),n,goals)for n in (16,32)}
        if m in ('sham','restored'):
            for n,a in scores.items():
                z=out['original']['scores'][n]
                require(all(a[key]==z[key]for key in ('features','head','q','hits')),'identical')
        out[m]=dict(body=u,charge=charge,scores=scores,witness=separate(v['s'],u['s']))
    return dict(g=g,k=k,sha=t['sha'],arms=out)


if __name__=='__main__':
    t,r=read('buy-rival'),read('project-rival')
    archive('cuts',lambda g,k:unit(t[g,k],r[g,k]))
