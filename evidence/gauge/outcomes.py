"""Primary contrasts against every rival. All effects preserve practice-group pairing."""
from itertools import combinations
from math import fsum
import gzip,json,sys
from .records import FIRST,LAWS,ROOT,read,path,pack,canonical,digest,commit_once,require
from .results import FAMILY,RAD,tally,delta,totals
from .buyer import BUYERS
from .action import POLICIES
from .curve import VARIANTS,ORDERS
from .service import METHODS,REQUESTS
from .later import extra_read
from .generate import stable as original
from .preserve import stable as edited

PRIMARY='preserve-both'
SCHEDULES=('horizon','info')


def series(v):
    require(len(v)==8,'membership')
    return dict(group=v,points=100*fsum(v)/8,met=sum(x>=.95 for x in v))


def replay(b):
    fees={}
    for stage in ('fit','learn','preserve'):
        data=read(stage+'-'+b)
        reset=read(stage+'-again-'+b)
        for i,z in data.items():
            a=reset[i]
            require(a['sha']==z['sha'] and a['actions']==0,'replay')
            if stage=='fit':
                expected={p:digest(canonical(v['pool'])) for p,v in z['logs'].items()}
                require(a['seals']==expected,'solver replay')
            else:
                require(a['seal']==(original if stage=='learn' else edited)(z),'reconstruction')
        fees[stage]=totals([a['cost'] for a in reset.values()])
    return fees


def report():
    old=json.loads(gzip.decompress(path('paired').read_bytes()))
    arms={}
    charges={}
    effects={}
    def diff(label,v,u):
        require(label not in effects,'duplicate')
        effects[label]=delta(v,u)

    for b in POLICIES:
        cells,charges[b]=tally(b)
        for (k,p,m),v in cells.items():
            key='/'.join((b,k,p))
            arms[key+'/'+m]=v
            if m!=PRIMARY:
                diff('solver/'+key+'/'+m,cells[k,p,PRIMARY]['group'],v['group'])
    verified=json.loads((ROOT/'review'/'extended_read.json').read_bytes())
    require(digest(canonical(arms))==verified['all_scores'],'independent endpoint summary')
    all_arms={**old['arms'],**arms}
    for k in LAWS:
        for p in ('16','32'):
            scores={b:all_arms['/'.join((b,k,p,PRIMARY))]['group'] for b in BUYERS+POLICIES}
            for (a,v),(b,u) in combinations(scores.items(),2):
                if a in POLICIES or b in POLICIES:
                    diff('/'.join(('buyer',k,p,a,b)),v,u)
            for b in POLICIES:
                key='/'.join((b,k,p,'preserve-'))
                cut=key+('format' if k=='Flux' else 'history')
                for m in ('sham','both'):
                    diff(key+m+'-cut',arms[key+m]['group'],arms[cut]['group'])
                diff(key+'cut-marginal',arms[cut]['group'],arms[key[:-9]+'fit-marginal']['group'])

    auxiliary={}
    def profile(title,rows,primary):
        vals={m:[r[m]['q'] for r in rows] for m in rows[0]}
        for m,v in vals.items():
            auxiliary[title+'/'+m]=series(v)
            if m!=primary:
                diff(title+'/'+primary+'-'+m,vals[primary],v)
        return vals

    rec=read('transfer',FIRST+20000)
    late=read('late-grade')
    for k in LAWS:
        for n in ('4','8','16'):
            prefix='transfer/'+k+'/'+n
            u=profile(prefix,[z['scores'][n] for (_,j),z in rec.items() if k==j],'intact')
            diff(prefix+'/deleted-misleading',u['deleted'],u['misleading'])
    twins=extra_read('twins-grade')
    cohorts={k:[v for (_,j),v in late.items() if k==j] for k in LAWS}
    for j,z in enumerate(twins[0]['rows']):
        a=[v['rows'][j] for v in twins]
        tag=lambda t: (t['k'],str(t['r']),str(t['change']))
        require(all(tag(x)==tag(z) for x in a),'pairs')
        cohorts['twins/'+'/'.join(tag(z))]=a
    for label,units in cohorts.items():
        for n in ('24','32'):
            prefix='late/'+label+'/'+n+'/'
            chosen={}
            for branch in units[0]['rows']:
                v=profile(prefix+branch,[r['rows'][branch][n] for r in units],'revised')
                chosen[branch]=v['revised']
            for m,w in chosen.items():
                if m!='actual':
                    diff(prefix+'actual-'+m,chosen['actual'],w)

    work={}
    curves={}
    for b in SCHEDULES:
        grades=read('delivery-'+b)
        times=read('service-'+b)
        early=read('curve-'+b)
        for k in LAWS:
            ids=[(g,k) for g in range(FIRST,FIRST+8)]
            for name,ds in REQUESTS.items():
                title='/'.join(('service',b,k,name))
                for n in ds:
                    profile(title+'/'+str(n),[dict((m,z[str(n)]) for m,z in
                        grades[i]['marks'][name].items()) for i in ids],'retained')
                ticks={}
                for m in METHODS:
                    data=[times[i]['runs'][name]['runs'][m] for i in ids]
                    final=[v['rows']['32']['cumulative'] for v in data]
                    ticks[m]=[a['cpu'] for a in final]
                    require(max(ticks[m])<=5,'comparison scale')
                    requests=[z for v in data for z in v['rows'].values()]
                    work[title+'/'+m]=dict(totals(final),group=ticks[m],
                        setup=sum(v['load']['cpu'] for v in data),
                        variable=max(z['storage'] for z in requests),
                        skipped=sum(z['skipped'] for z in requests),
                        delivery=sum(z['bytes'] for z in requests),
                        failed=sum(not z['ok'] for z in requests))
                for m,v in ticks.items():
                    if m!='retained':
                        diff(title+'/saving-'+m,[.8*x/5 for x in v],[x/5 for x in ticks['retained']])

            lines=[early[i]['lines'] for i in ids]
            for m in VARIANTS:
                key='/'.join((b,k,m))
                v=[z[m] for z in lines]
                curves[key]=dict(points=[fsum(x)*12.5 for x in zip(*(a['q'] for a in v))],
                    primitive=[fsum(x)*12.5 for x in zip(*(a['primitive'] for a in v))],
                    refit=12.5*fsum(z['refit32'] for z in v),solved=sum(not z['censored'] for z in v),
                    cost=fsum(z['capped'] for z in v)/8)
                for j,n in enumerate(ORDERS):
                    diff('gain/'+key+'/'+str(n),[z['q'][j] for z in v],[z['q'][0] for z in v])
                    if m!='live':
                        require(all(z['live']['q'][0]==z[m]['q'][0] for z in lines),'initial')
                        diff('practice/'+key+'/'+str(n),[z['live']['q'][j] for z in lines],
                             [z[m]['q'][j] for z in lines])
    tests=len(old['analyses'])+len(effects)
    require(tests<=FAMILY and all(x[-2]<=0<=x[-1] for x in effects.values()),'family')
    return dict(arms=arms,charges=charges,auxiliary=auxiliary,work=work,curves=curves,effects=effects,
                replays={b:replay(b) for b in SCHEDULES},tests=tests,radius=RAD,
                grades=8*len(arms),failed=sum(v['failed'] for v in arms.values()))


if __name__=='__main__':
    r=report()
    if '--save' in sys.argv:
        commit_once(path('outcomes'),pack(r))
    else:
        require(canonical(r)==gzip.decompress(path('outcomes').read_bytes()),'reconstruction')
    print(r['grades'],len(r['effects']),r['tests'],r['failed'],r['radius'])
