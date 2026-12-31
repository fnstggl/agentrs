"""Revision at a common deadline. New evidence versus reusing a previous prefix."""
from functools import lru_cache
import json,gzip
import sys
from .records import (FIRST,CACHE,read,archive,measure,total,require,digest,canonical,commit_once,path,pack)
from .port import price,check
from .search import prepare,propose,model
from .bind import materialize
from .logic import fit,choose
from .solve import scan,syntax

ALT=567400


@lru_cache(1)
def prior(h):
    return measure(model,h,'live',1000)


def improve(net,x,y):
    data=prepare(x,y)
    code,log=propose(data,'live',net)
    d=materialize(code,x,y)
    return dict(d,code=code,offers=digest(canonical(log)))


def first(x,y):
    _,summary=scan(x,y)
    return choose(syntax(summary['minimum'],bool(summary['static'])),x,y)


def branches(t):
    x,y=t['x'],t['y']
    check(x,y)
    return dict(actual=(x,y),replay=(x[:16]*2,y[:16]*2),
                neutral=(x[:16]+x[:2]*8,y[:16]+y[:2]*8),
                withhold=(x[:24]+x[:8],y[:24]+y[:8]))


def compare(a,b,x,y):
    left=fit(a,x,y)
    right=fit(b,x,y)
    return dict(old=left,new=right,change=right['errors']<left['errors'])


def unit(t,h,locked=None):
    net,load=prior(h)
    a,c=measure(improve,net,t['x'][:16],t['y'][:16])
    start=dict(a,cost=total(c,load))
    if locked is not None:
        require(a['sha']==locked['arms']['live']['sha'],'16 order')
        start['cost']=locked['arms']['live']['cost']
    rows={}
    for m,(x,y) in branches(t).items():
        b,f=measure(improve,net,x,y)
        conv,d=measure(first,x,y)
        choice,cmp=measure(compare,a,b,x,y)
        if locked is not None and m=='actual':
            require(b['sha']==locked['arms']['live-cold']['sha'],'rebuild')
        charge=total(load,f)
        rows[m]=dict(prefix=digest(canonical([x,y])),candidate=dict(b,cost=charge),choice=choice,
                     fee=cmp,revision=total(charge,cmp),first=dict(conv,cost=d))
    return dict(g=t['g'],k=t['k'],sha=t['sha'],base=start,rows=rows,initial=c,load=load)


def twin(g,k,reverse):
    from .host import schedule,install,marks
    ids,s=install(g,k)
    a,b,c,e=[1<<ids[j] for j in (0,2,4,8)]
    d=1<<ids[3]
    x=schedule(g,'uniform')
    for i in range(2,24):
        x[i]=[(t|d if t&b else t&~d) for t in x[i]]
    x[24]=[a,b,c,e,0,0,0,0]
    if reverse:
        ids[2],ids[3]=ids[3],ids[2]
    y=[]
    tags=[]
    for i,w in enumerate(x):
        tags.append(digest(canonical([x[:i],y,w])))
        y.append(marks(k,ids,s,w))
    return dict(g=g,k=k,reverse=reverse,x=x,y=y,sha=digest(canonical([x,y])),tags=tags,
                prices={str(n):price(n) for n in (16,32)})


def pairs(g):
    items=[]
    for k in ('Sequence','Concurrent'):
        for rev in (False,True):
            v,c=measure(twin,g,k,rev)
            t=dict(v,cost=c)
            r=unit(t,g-ALT)
            if rev:
                p=items[-1]['tape']
                require(t['x']==p['x'] and t['y'][:24]==p['y'][:24] and
                        t['y'][24][:3]==p['y'][24][:3] and t['y'][24][3]!=p['y'][24][3] and
                        r['base']['sha']==items[-1]['fit']['base']['sha'],'disclosure')
            items.append(dict(tape=t,fit=r))
    return items


def specials(stage):
    a=json.loads(gzip.decompress(path(stage).read_bytes()))
    require([q['g'] for q in a]==list(range(ALT,ALT+8)) and
            all(len(q['items'])==4 for q in a),'groups')
    return a


def store(stage,fn):
    if path(stage).exists():
        specials(stage)
        return
    entries=[]
    for g in range(ALT,ALT+8):
        p=CACHE/stage/f'{g}.json'
        p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():
            commit_once(p,canonical(fn(g)))
        entries.append(dict(g=g,items=json.loads(p.read_bytes())))
        print(stage,g,flush=True)
    commit_once(path(stage),pack(entries))


if __name__=='__main__':
    if sys.argv[1]=='common':
        t=read('tapes-ent')
        saved=read('search-ent')
        archive('late',lambda g,k:unit(t[g,k],g-FIRST,saved[g,k]))
    else:
        require(sys.argv[1]=='pairs','panel')
        store('pairs',pairs)
