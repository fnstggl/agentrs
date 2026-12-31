"""Count fresh service crossings and preserve every censored cost."""
import gzip,sys
from math import fsum
from lab.integer_batch import run
from .records import RULES,read,archive,require,digest,canonical,eligible,measure,path,pack,commit_once
from .grade import quality
from .logic import restore,fit
from .search import MODELS
from gauge.results import FAMILY,delta

ORDERS=(0,1,2,4,8,16,32)


def assess(early,t,goal):
    out={}
    for p,v in early['rows'].items():
        n=int(p)
        x,y=t['x'][:n],t['y'][:n]
        if n:
            require(early['logs'][p]['prefix']==digest(canonical([x,y])),'evidence')
        out[p]={}
        for m,d in v.items():
            head=fit(d,x,y) if n else dict(flip=0)
            require(head==d['head'],'sign')
            test=run(restore(d),goal['x'])^head['flip']
            q=quality(test,goal['y'])
            ok=eligible(d['cost'])
            out[p][m]=dict(q,ok=ok,q=q['equal']/3072 if ok else 0)
    return out


def unit(e,t,g,grades,s):
    q,c=measure(assess,e,t,g)
    lines={}
    for b,v in grades.items():
        lines[b]={}
        for m in MODELS:
            a=v['arms'][m]
            values=[q[str(n)]['start' if n<=2 else m]['q'] for n in ORDERS[:5]]
            values+=[a['16']['q'],v['arms'][m+'-cold']['32']['q']]
            hits=[n for n,z in zip(ORDERS,values) if z>=.95]
            lines[b][m]=dict(q=values,primitive=[values[0]]*6,refit=a['32']['q'],
                   gain=[r-values[0] for r in values],censored=not hits,
                   price=26*min(hits or [32]),reversed=any(n>min(hits) and r<.95
                   for n,r in zip(ORDERS,values)) if hits else False)
    require(s['records']['many']['cold']['8']['prediction']==q['8']['live']['prediction'],'service')
    return dict(g=t['g'],k=t['k'],early=q,lines=lines,cost=c)


def summary():
    data=read('curve')
    cells={}
    effects={}
    for k in RULES:
        rows=[z for (_,j),z in data.items() if j==k]
        for b in ('uniform','ent'):
            for m in MODELS:
                label='/'.join((b,k,m))
                a=[z['lines'][b][m] for z in rows]
                cells[label]=dict(points=[fsum(v)*12.5 for v in zip(*(z['q'] for z in a))],
                      mean_cost=fsum(z['price'] for z in a)/8,censored=sum(z['censored'] for z in a),
                      reversed=sum(z['reversed'] for z in a),refit=12.5*fsum(z['refit'] for z in a))
                for j,p in enumerate(ORDERS):
                    v=[z['q'][j] for z in a]
                    effects[label+'/gain/'+str(p)]=delta(v,[z['q'][0] for z in a])
                    if m!='live':
                        effects[label+'/practice/'+str(p)]=delta([z['lines'][b]['live']['q'][j] for z in rows],v)
    import json
    n=len(json.loads(gzip.decompress(path('effects').read_bytes()))['effects'])+len(effects)
    require(n<=FAMILY and all(l[-2]<=0<=l[-1] for l in effects.values()),'comparison family')
    return dict(total=n,cells=cells,effects=effects,failed=sum(not v['ok'] for z in data.values()
            for d in z['early'].values() for v in d.values()))


if __name__=='__main__':
    if '--save' in sys.argv:
        e,t,g=[read(m) for m in ('early','tapes-uniform','goals')]
        grades={b:read('judged-'+b) for b in ('uniform','ent')}
        s=read('service-grade-ent')
        archive('curve',lambda h,k:unit(e[h,k],t[h,k],g[h,k],
                {b:a[h,k] for b,a in grades.items()},s[h,k]))
        commit_once(path('learning'),pack(summary()))
    r=summary()
    require(canonical(r)==gzip.decompress(path('learning').read_bytes()),'curve')
    print(r['total'],r['failed'])
    for k,v in r['cells'].items():
        if k.endswith('/live'):
            print(k,[round(q,2) for q in v['points']],v['censored'],v['reversed'],v['mean_cost'])
