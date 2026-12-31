"""Edit canonical D01 tables and re-evaluate from a cold start."""
import json
from lab.graph import Program
from . import host,grade,diagnose as d
from .records import measure,total,archive,read,require,digest
from .compile import emit


def intervene(s,anchor,kind):
    require(s[0]==anchor[0],'same architecture')
    v=emit(anchor if kind=='cut' else s)
    if kind in ('sham','history'):
        obj=json.loads(v['raw'])
        changed=[]
        for i,t in enumerate(obj['nodes']):
            if t[0]!='gather':
                continue
            q=t[2]
            if kind=='sham' and len(q)==288 and sum(q[:256])==128 and max(q)==1:
                q[256:]=[1]*32
                changed.append(i)
            if kind=='history' and len(q)==54:
                q[:]=[q[9*(j//9)] for j in range(54)]
                changed.append(i)
        require(bool(changed)==(kind=='sham' or s[0]>=2),'target')
        raw=Program(obj).dump()
        v.update(raw=raw,sha=digest(raw.encode()),bytes=len(raw),tables=changed,operation=kind)
    return v


def unit(t,r,z):
    g,k=t['g'],t['k']
    require(t['sha']==r['sha']==z['sha'],'tape')
    v=r['arms']['joint-learning']
    a=z['arms']['reheat-minimum']
    require(a['sha']==v['work']['anchor'],'anchor')
    goals=host.goals(g,k)
    out={}
    for m in ('original','cut','sham','history','restored'):
        u,c=measure(intervene,v['s'],a['s'],m)
        if m in ('original','restored'):
            require(u['raw']==v['raw'],'restore')
        if m=='cut':
            require(u['raw']==a['raw'],'substitution')
        if m=='sham':
            require(all(u[j]==v[j] for j in ('charge','cells','nodes','bytes')),'layout')
        probe=grade.counts(u['raw'],[[1023,31],[31,31]]).tolist()
        if m=='history':
            require(probe[0][1]==probe[1][1]==0,'collision')
        bills=total(v['cost'],c)
        scores={n:grade.one(t,dict(u,cost=bills),n,goals) for n in (16,32)}
        if m in ('sham','restored'):
            for n,row in scores.items():
                ref=out['original']['scores'][n]
                require(all(row[j]==ref[j] for j in ('features','head','q','ok')),'semantic equality')
        out[m]=dict(body=u,charge=bills,probe=probe,scores=scores)
    return dict(g=g,k=k,sha=t['sha'],arms=out)


if __name__=='__main__':
    t,r,z=[read(m+'-active') for m in ('buy','last','base')]
    archive('cuts',lambda g,k:unit(t[g,k],r[g,k],z[g,k]))
