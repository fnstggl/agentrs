"""Aggregate exact paired observations at the practice-group level."""
from collections import defaultdict
from itertools import combinations
from math import fsum,ceil,log
import gzip,sys,json
from .records import FIRST,RULES,read,canonical,pack,path,digest,require,commit_once
from gauge.results import FAMILY,RAD,delta,totals

BUYERS=('uniform','persistent','cover','adaptive','ent','disagree')
LEARNED=('uniform','ent')


def series(vals):
    require(len(vals)==8,'history')
    return dict(group=vals,points=12.5*fsum(vals),service=sum(x>=.95 for x in vals))


def read_pairs():
    import json
    d=json.loads(gzip.decompress(path('pairs-grade').read_bytes()))
    require([u['g'] for u in d]==list(range(567400,567408)),'groups')
    return d


def analysis():
    groups=defaultdict(list)
    costs={}
    effects={}
    work={}
    def add(key,v,u):
        require(key not in effects,'repeated contrast')
        effects[key]=delta(v,u)
    def profile(key,rows,primary):
        vals={m:[z[m]['q'] for z in rows] for m in rows[0]}
        for m,line in vals.items():
            groups[key+'/'+m]=line
            if m!=primary:
                add(key+'/'+primary+'-'+m,vals[primary],line)
        return vals

    grade_count=failed=0
    diagnostic={}
    for b in BUYERS:
        t=read('tapes-'+b)
        costs[b+'/buy']=totals([z['cost'] for z in t.values()])
        if b in ('ent','disagree','adaptive'):
            q=read('check-'+b)
            for i,z in q.items():
                require(z['sha']==t[i]['sha'] and z['actions']==0,'replay')
            costs[b+'/replay']=totals([z['cost'] for z in q.values()])
        for stage,mark,label in [('fit','grade','family'),('search','judged','learn'),('full','finish','all')]:
            if stage!='fit' and b not in LEARNED:
                continue
            proposals=read(stage+'-'+b)
            rows=read(mark+'-'+b)
            for (g,k),u in rows.items():
                p=proposals[g,k]
                require(u['sha']==p['sha']==t[g,k]['sha'],'scope')
                allowed={**p['arms'],**u.get('extras',{})}
                require(allowed.keys()==u['arms'].keys(),'arms')
                for m,z in u['arms'].items():
                    require(set(z)==({'32'} if m.endswith('-cold') else {'16','32'}),'deadlines')
                    artifact=allowed[m]
                    for n,r in z.items():
                        require(r['artifact']==artifact['sha'] and
                            r['equal']+r['fp']+r['fn']==3072 and r['q']==r['equal']*r['ok']/3072,'accuracy')
                        key='/'.join((b,k,n,label+'-'+m))
                        groups[key].append(r['q'])
                        grade_count+=1
                        failed+=int(not r['ok'])
                        if key not in diagnostic:
                            diagnostic[key]=defaultdict(int)
                        a=diagnostic[key]
                        for c in ('fp','fn','persistent','uniform','reference_available','reference_selected'):
                            a[c]+=int(r.get(c,0))
                        a['exact_prefix']+=int(r['head']['errors']==0)
                        if m in u.get('tests',{}):
                            a['exact_function']+=int(u['tests'][m]['exact'])
            costs[b+'/'+stage+'-judge']=totals([v['cost'] for v in rows.values()])
            if stage!='full':
                costs[b+'/'+stage+'-fit']=totals([z['all'] for v in proposals.values()
                                                 for z in v['logs'].values()])
            else:
                costs[b+'/all-sweep']=totals([z['sweep'] for v in proposals.values()
                                              for z in v['logs'].values()])
        if b in LEARNED:
            a=read('search-again-'+b)
            costs[b+'/learn-replay']=totals([z['cost'] for z in a.values()])
            require(all(z['actions']==0 for z in a.values()),'identity')
    for k in RULES:
        for n in ('16','32'):
            for b in BUYERS:
                label='/'.join((b,k,n))+'/'
                options={key[len(label):]:v for key,v in groups.items() if key.startswith(label)}
                for (m,v),(a,w) in combinations(sorted(options.items()),2):
                    add('solver/'+label+m+'-'+a,v,w)
            for m in ('family-first','family-medoid','family-vote','learn-live'):
                for b,c in combinations(LEARNED if m=='learn-live' else BUYERS,2):
                    key='/'.join((k,n,m))
                    add('buyer/'+key+'/'+b+'-'+c,groups[b+'/'+key],groups[c+'/'+key])

    transfer=read('transfer',FIRST+20000)
    late=read('late-grade')
    cohorts={k:[z['rows'] for (_,j),z in late.items() if j==k] for k in RULES}
    pairs=read_pairs()
    for k in RULES[-2:]:
        for r in (False,True):
            label='pair/'+k+'/'+str(r)
            cohorts[label]=[t['rows'] for q in pairs for t in q['items'] if t['k']==k and t['reverse']==r]
    for k,selected in cohorts.items():
        branches={}
        for branch in selected[0]:
            key='late/'+k+'/'+branch
            branches[branch]=profile(key,[v[branch] for v in selected],'revised')['revised']
        for label in ('withhold','neutral','replay'):
            add('late/'+k+'/actual-'+label,branches['actual'],branches[label])
    for k in RULES:
        for n in ('12','16'):
            name='wire/'+k+'/'+n
            rows=[z['records'][n] for (_,j),z in transfer.items() if j==k]
            v=profile(name,rows,'intact')
            add(name+'/local-misleading',v['local'],v['misleading'])

    for b in LEARNED:
        t=read('service-'+b)
        q=read('service-grade-'+b)
        for k in RULES:
            ids=[(g,k) for g in range(FIRST,FIRST+8)]
            for name,ds in (('many',('8','12','16','32')),('single',('32',))):
                key='/'.join(('work',b,k,name))
                for n in ds:
                    rows=[{m:z[n] for m,z in q[i]['records'][name].items()} for i in ids]
                    profile(key+'/'+n,rows,'retained')
                times={}
                for m in rows[0]:
                    streams=[t[i]['runs'][name]['streams'][m] for i in ids]
                    charges=[s['rows']['32']['bill'] for s in streams]
                    times[m]=[c['cpu'] for c in charges]
                    require(max(times[m])<=5,'work scale')
                    out=[r for s in streams for r in s['rows'].values()]
                    work[key+'/'+m]=dict(totals(charges),group=times[m],
                        loads=fsum(s['load']['cpu'] for s in streams),bytes=sum(z['wire'] for z in out),
                        stored=max(z['stored'] for z in out),hits=sum(sum(z['cache']) for z in out),
                        misses=sum(not z['ok'] for z in out))
                for m,v in times.items():
                    if m!='retained':
                        add(key+'/saving-'+m,[x*.8/5 for x in v],[x/5 for x in times['retained']])
    require(len(effects)<=FAMILY and all(x[-2]<=0<=x[-1] for x in effects.values()),'95%')
    return dict(grades=grade_count,missed=failed,descriptive=diagnostic,
                cells={k:series(v) for k,v in groups.items()},cost=costs,streams=work,
                radius=RAD,n_at_margin=ceil(2*log(2*FAMILY/.05)*24**2),effects=effects)


if __name__=='__main__':
    a=analysis()
    if '--save' in sys.argv:
        commit_once(path('effects'),pack(a))
    else:
        require(gzip.decompress(path('effects').read_bytes())==canonical(a),'verification')
    print(a['grades'],len(a['effects']),a['missed'],a['radius'],a['n_at_margin'])
