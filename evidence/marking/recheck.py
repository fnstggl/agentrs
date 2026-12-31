"""Recompute revision choice and signed word quality in an isolated grading process."""
import sys
from lab.integer_batch import run
from .late import specials,store,branches
from .host import install,marks,goals
from .records import archive,read,canonical,digest,measure,require,eligible
from .logic import fit,restore
from .grade import quality


def score(t,v,goal):
    require(v['sha']==t['sha']==digest(canonical([t['x'],t['y']])),'cohort')
    cache={}
    results={}
    for branch,(x,y) in branches(t).items():
        a=v['base']
        d=v['rows'][branch]
        require(d['prefix']==digest(canonical([x,y])),'data')
        b=d['candidate']
        def test(r,bill):
            h=r['sha']
            vm=restore(r)
            if h not in cache:
                cache[h]=run(vm,goal['x'])
            head=fit(r,x,y)
            z=quality(cache[h]^head['flip'],goal['y'])
            ok=eligible(bill) and eligible(t['cost'],10)
            return dict(z,q=z['equal']/3072 if ok else 0,ok=ok,head=head,artifact=h)
        old=test(a,a['cost'])
        new=test(b,b['cost'])
        change=new['head']['errors']<old['head']['errors']
        require(d['choice']==dict(old=old['head'],new=new['head'],change=change),'rule')
        live=test(b if change else a,d['revision'])
        fixed=test(d['first'],d['first']['cost'])
        results[branch]=dict(frozen=old,fresh=new,revised=live,conventional=fixed)
    return results


def unit(t,f,goal):
    rows,fee=measure(score,t,f,goal)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],rows=rows,cost=fee)


def cohort(g,items):
    out=[]
    for row in items:
        t=row['tape']
        k=t['k']
        ids,s=install(g,k)
        if t['reverse']:
            ids[2],ids[3]=ids[3],ids[2]
        x=goals(g,k)['x']
        y=[marks(k,ids,s,w) for w in x]
        v=unit(t,row['fit'],dict(x=x,y=y))
        out.append(dict(v,reverse=t['reverse'],goals=digest(canonical([x,y]))))
    return out


if __name__=='__main__':
    if sys.argv[1]=='common':
        t=read('tapes-ent')
        f=read('late')
        z=read('goals')
        archive('late-grade',lambda g,k:unit(t[g,k],f[g,k],z[g,k]))
    else:
        require(sys.argv[1]=='pairs','panel')
        q={v['g']:v['items'] for v in specials('pairs')}
        store('pairs-grade',lambda g:cohort(g,q[g]))
