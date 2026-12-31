"""Check the auxiliary comparisons, including harm, erasure, capacity and calibration."""
import gzip,sys
from itertools import combinations
from .records import read,LAWS,path,canonical,pack,commit_once,require,digest,FIRST
from .overall import diff,RAD
from .reason import stable,LEVELS
from .service import METHODS,DEADLINES


def strata(d,k):
    v=[z for (g,h),z in d.items() if h==k]
    require(len(v)==8,'paired')
    return v


def compare(v,fn,names,scale=3072):
    return {a+'-'+b:diff([fn(r,a) for r in v],[fn(r,b) for r in v],scale)
            for a,b in combinations(names,2)}


def test():
    effects={}
    counts={}
    for b in ('rival','delayed'):
        f,t=read('learn-'+b),read('learn-again-'+b)
        for i,z in f.items():
            require(t[i]['seal']==stable(z) and t[i]['actions']==0,'replay')
        fixed,t=read('plain-'+b),read('again-plain-'+b)
        for i,z in fixed.items():
            require(t[i]['released']=={m:w['sha'] for m,w in z['arms'].items()},'replay')
        services,grades=read('service-'+b),read('service-grade-'+b)
        curves=read('curve-grade-'+b)
        require(all(z['ok'] and z['exact'] for v in grades.values() for w in v['scores'].values()
                    for x in w.values() for z in x.values()),'service')
        for k in LAWS:
            a,d,c=map(lambda s:strata(s,k),(services,grades,curves))
            for n in ('0','1','2','4','8','16','32'):
                effects[f'practice/{b}/{k}/{n}']=compare(c,lambda r,m:r['arms'][m]['orders'][n]['hits'],LEVELS)
            for mode,deadlines in DEADLINES.items():
                key=f'{b}/{k}/{mode}'
                for n in deadlines:
                    scores=lambda r,m:r['scores'][mode][m][str(n)]['hits']
                    effects['grade/'+key+'/'+str(n)]=compare(d,scores,METHODS)
                costs={}
                for m in METHODS:
                    streams=[z['arms'][mode][m] for z in a]
                    costs[m]=[min(5,w['32']['total']['cpu']) for w in streams]
                    rows=[p for z in streams for p in z.values()]
                    counts[key+'/'+m]=dict(cpu=costs[m],requests=sum(z.get('requests',0) for z in rows),
                         saved=sum(z.get('old',0) for z in rows),bytes=max(z['bytes'] for z in rows),
                         sent=sum(z['sent'] for z in rows),peak=max(z['cost']['kib'] for z in rows))
                # Positive means the retained arm clears the 20 percent reduction.
                effects['cpu/'+key]={m:diff([.8*x for x in costs[m]],costs['retained'],5)
                                   for m in METHODS[1:]}
    for b in ('rival','strips'):
        data=read('late-grade-'+b)
        for k in LAWS:
            v=strata(data,k)
            for n in ('24','32'):
                names=list(v[0]['cases'])
                for branch in names:
                    def hits(r,m):
                        j=branch if m in ('frozen','revised','fresh') else m
                        return r['cases'][j]['scores'][n][m if j==branch else 'revised']['hits']
                    arms=['revised','frozen','fresh']+[m for m in ('neutral','repeated') if m!=branch]
                    effects[f'late/{b}/{k}/{branch}/{n}']=compare(v,hits,arms)
    data=read('transfer',FIRST+20000)
    for k in LAWS:
        for n in ('4','8','16'):
            effects[f'transfer/{k}/{n}']=compare(strata(data,k),lambda r,m:r['scores'][n][m]['hits'],
                    ['intact','deleted','wrong','restored','misleading'])
    size=sum(map(len,effects.values()))
    require(size+147950<=200000 and all(v[2]<=0<=v[3] for vals in effects.values()
                                     for v in vals.values()),'family')
    return dict(pairs=size,radius=RAD,effects=effects,service=counts)


if __name__=='__main__':
    data=test()
    if '--save' in sys.argv:
        commit_once(path('paired'),pack(data))
    else:
        require(gzip.decompress(path('paired').read_bytes())==canonical(data),'readback')
    print(data['pairs'],digest(canonical(data)))
