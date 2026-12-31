"""Read immutable unit records. Pair by installation and practice history."""
import gzip,json,itertools,sys
from collections import Counter,defaultdict
from math import fsum
import numpy as np
from .records import FIRST,RULES,DESIGNS,pack,canonical,digest,require,path,commit_once,read,total,eligible
from .secondary import RECEIVER,LATE
from gauge.results import delta,FAMILY,totals
from .live import CHECKS,SCALE

FULL=('uniform','design')
STAGES=('fit','rival','refine','learn','scale','joint','veto')
NS=(0,1,2,4,8,16,32)


def avg(line):
    require(len(line)==8,'pairing')
    return 12.5*fsum(line)


def table():
    values=defaultdict(lambda:defaultdict(list))
    count=Counter()
    effects={}
    costs={}
    selection={}
    early={}
    def add(name,a,b):
        require(name not in effects,'contrast collision')
        effects[name]=delta(a,b)
    def result(stage,group,label,primary,plus=()):
        cell=values[group]
        for m,v in cell.items():
            if m!=primary:
                add('/'.join((stage,group,label,m)),cell[primary],v)
        for i,j in plus:
            add('/'.join(('extra',group,i,j)),cell[i],cell[j])
    def grade(stage,buy,first,label):
        data=read(stage,first)
        grades=read('grade-'+stage,first)
        fees=[]
        for (g,k),u in grades.items():
            z=data[g,k]
            t=buy[g,k]
            require(z['sha']==t['sha']==u['sha']==digest(canonical([t['x'],t['y']])),'record')
            programs={**z['arms'],**u.get('extras',{})}
            require(programs.keys()==u['arms'].keys(),'actions')
            if first==FIRST:
                for n,l in z['logs'].items():
                    fees.append(l['all'])
                    require(l['prefix']==digest(canonical([t['x'][:int(n)],t['y'][:int(n)]])),'fit boundary')
            for arm,marks in u['arms'].items():
                if first==FIRST:
                    require(set(marks)==({'32'} if arm.endswith('-cold') else {'16','32'}),'budgets')
                obj=programs[arm]
                require(obj['sha']==digest(obj['raw'].encode()),'program')
                for n,v in marks.items():
                    cap=int(n)
                    mask=np.unpackbits(np.frombuffer(bytes.fromhex(v['mask']),dtype=np.uint8))
                    require(len(mask)==2048 and int(mask.sum())==v['hits'],'goal')
                    require(v['artifact']==obj['sha'] and v['prefix']==digest(canonical(
                        [t['x'][:cap],t['y'][:cap]])),'deployed')
                    ok=t['ok'] and eligible(total(obj['cost'],v['fee']))
                    require(v['ok']==ok and v['q']==v['hits']/2048*ok,'grade')
                    count['graded']+=1
                    count['failed']+=int(not ok)
                    count[stage]+=1
                    group='/'.join((label,k,n))
                    if first==FIRST:
                        name='veto-'+arm if stage.startswith("veto-") and arm.startswith("shift") else arm
                    elif first==RECEIVER:
                        name=stage+'-'+arm
                    else:
                        name=arm
                    a=values[group][name]
                    require(len(a)==g-first,'duplicate or omitted '+stage+' '+name)
                    a.append(v['q'])
                if arm in ('restore','sham','restore-cold','sham-cold') and stage.startswith('learn-'):
                    main='live'+('-cold' if arm.endswith('cold') else '')
                    if arm.startswith('restore'):
                        require(programs[main]['raw']==obj['raw'],'restore')
                    for n,v in marks.items():
                        w=u['arms'][main][n]
                        require(v['feature']==w['feature'] and v['prediction']==w['prediction'],'identity')
        if fees:
            costs[stage+'/run']=totals(fees)
        costs[stage+'/judge']=totals([v['cost'] for v in grades.values()])
    for b in DESIGNS:
        buy=read('buy-'+b)
        check=read('play-'+b)
        require(all(t['sha']==check[i]['sha'] and check[i]['actions']==0 for i,t in buy.items()),'replay')
        costs[b+'/acquire']=totals([z['cost'] for z in buy.values()])
        costs[b+'/play']=totals([z['cost'] for z in check.values()])
        for stage in STAGES if b in FULL else STAGES[:3]:
            grade(stage+'-'+b,buy,FIRST,b)
        if b in FULL:
            fit,again=read('learn-'+b),read('replay-'+b)
            costs[b+'/audit']=totals([u['cost'] for u in again.values()])
            for i,p in fit.items():
                for n,s in (('16',''),('32','-cold')):
                    require(again[i]['actions']==0 and
                        again[i]['log'][n]['sha']==p['arms']['live'+s]['sha'],'identity')
            for k in RULES:
                for n in ('16','32'):
                    key='/'.join((b,k,n))
                    v=values[key]
                    v['audit']=v['live'][:]
                    if n=='32':
                        v['audit-cold']=v['live-cold'][:]
                    extra=[('sham','cut'),('cut','best'),('joint','live'),('joint','joint-loss'),
                           ('joint','seed'),('short','initial'),('long','long-repeat'),('long','long-shift')]
                    if n=='32':
                        extra+=[('live-cold','live'),('consensus-cold','live-cold')]
                    # Identity is kept in the table and excluded from competition.
                    for i in ('live','joint','true'):
                        for j,vals in v.items():
                            if i!=j and not j.startswith('audit'):
                                add('/'.join(('main',key,i,j)),v[i],vals)
                    for i,j in extra:
                        add('/'.join(('diagnostic',key,i,j)),v[i],v[j])
                    upper=[max(u,w) for u,w in zip(v['seed'],v['joint'])]
                    selection[key]=dict(oracle=avg(upper),learned=avg(v['true']),fixed=avg(v['sse']))
                    for m,z in list(v.items()):
                        if not m.startswith('audit'):
                            add('/'.join(('upper',key,m)),upper,z)
                    v['pair-ceiling']=upper
    for k in RULES:
        for n in ('16','32'):
            for a,b in itertools.combinations(DESIGNS,2):
                x,y=(values['/'.join((i,k,n))] for i in (a,b))
                for m in x.keys()&y.keys():
                    if not m.startswith('audit'):
                        add('/'.join(('buyers',k,n,a,b,m)),x[m],y[m])
    for stage in ('recipient','bind','accept'):
        grade(stage,read('buy-recipient',RECEIVER),RECEIVER,'recipient')
    grade('delay',read('buy-delay',LATE),LATE,'delay')
    for k in RULES:
        a='recipient/'+k+'/12'
        z=values[a]
        for m in ('recipient-transfer','bind-transfer','accept-transfer-true'):
            result('reuse',a,m,m)
        for m in ('recipient','bind'):
            require(z[m+'-transfer']==z[m+'-restore'],'recipient restoration')
            add('harm/'+a+'/'+m,z[m+'-delete'],z[m+'-mislead'])
        add('harm/'+a+'/select',z['bind-delete'],z['accept-mislead-true'])
        ceiling=[max(x,y) for x,y in zip(z['bind-delete'],z['bind-transfer'])]
        selection[a]=dict(oracle=avg(ceiling),learned=avg(z['accept-transfer-true']),fixed=avg(z['accept-transfer-sse']))
        d='delay/'+k+'/32'
        require(values[d]['restore']==values[d]['update'],'revision restoration')
        result('revision',d,'update','update')
    return values,effects,costs,selection,count,add


def report():
    values,effects,costs,selection,count,add=table()
    curves={}
    service={}
    for b in FULL:
        t,u=read('early-'+b),read('grade-early-'+b)
        w,q=read('work-'+b),read('grade-work-'+b)
        for i,z in t.items():
            require(z['sha']==u[i]['sha']==q[i]['sha']==w[i]['sha'],'workload')
            for n,a in z['windows'].items():
                for m,obj in a['arms'].items():
                    row=u[i]['windows'][n][m]
                    ok=eligible(total(obj['cost'],row['fee']))
                    require(row['artifact']==obj['sha'] and row['ok']==ok and row['prefix']==a['prefix'] and
                            row['q']==row['hits']/2048*ok,'early')
                    count['early']+=1
                    count['early_failed']+=int(not ok)
        for k in RULES:
            def groups(src):
                return [src[g,k] for g in range(FIRST,FIRST+8)]
            inv=groups(u)
            key=b+'/'+k
            early={}
            for m in (*CHECKS,*SCALE):
                v={0:[z['zero']/2048 for z in inv]}
                for n in (1,2,4,8):
                    v[n]=[z['windows'][str(n)]['live' if n<4 else m]['q'] for z in inv]
                for n in (16,32):
                    v[n]=values[key+'/'+str(n)][m]
                early[m]=v
                cross={}
                for variant in ('frozen','fresh'):
                    points=v.copy()
                    if variant=='fresh':
                        points[32]=values[key+'/32'][m+'-cold']
                    first=[next((n for n in NS if points[n][i]>=.9),None) for i in range(8)]
                    cross[variant]=dict(first=first,solved=sum(n is not None for n in first),
                        mean_capped=fsum(18*(32 if n is None else n) for n in first)/8,
                        final=avg(points[32]))
                curves[key+'/'+m]=dict(orders=v,averages={n:avg(x) for n,x in v.items()},
                    primitives={n:v[0] for n in (0,1,2,4,8,16)},cross=cross)
            for n in NS:
                for m,series in early.items():
                    add(f'learning/{key}/{n}/{m}/own',series[n],series[0])
                    if m!='initial':
                        add(f'learning/{key}/{n}/{m}/prior',series[n],early['initial'][n])
                for l,r in [('live','repeat'),('live','shift'),('live','short'),('long','long-repeat'),
                            ('long','long-shift'),('long','live')]:
                    add(f'learning/{key}/{n}/{l}/{r}',early[l][n],early[r][n])
            for tag in ('multi','final'):
                purchases=groups(w)
                grades=groups(q)
                spec=key+'/'+tag
                summary={}
                for m in purchases[0][tag]:
                    fees=[z[tag][m]['rows'] for z in purchases]
                    val=[z[tag][m] for z in grades]
                    times=[stream[-1]['cumulative'] for stream in fees]
                    deadlines=[e['n'] for e in fees[0]]
                    require(deadlines==([4,8,16,32] if tag=='multi' else [32]),'service')
                    count['requests']+=8*len(deadlines)
                    count['service_failed']+=sum(not r['ok'] for s in fees for r in s)
                    summary[m]=dict(cost=totals(times),cpu=[t['cpu'] for t in times],
                        quality={n:[v[j]['q'] for v in val] for j,n in enumerate(deadlines)},
                        missed=sum(v['q']<.9 for stream in val for v in stream),
                        peak=max(z['kept'] for stream in fees for z in stream))
                service[spec]=summary
                for m in summary:
                    if m=='retain':
                        continue
                    # Bounded cost difference with 20 percent required reduction.
                    left=[min(5.,v)/5 for v in summary['retain']['cpu']]
                    right=[.8*min(5.,v)/5 for v in summary[m]['cpu']]
                    add(f'cpu/{spec}/{m}',right,left)
                    for n in deadlines:
                        add(f'quality/{spec}/{m}/{n}',summary['retain']['quality'][n],summary[m]['quality'][n])
    require(len(effects)<=FAMILY,'simultaneous family')
    return dict(units=values,quality={key:{m:avg(v) for m,v in cell.items()} for key,cell in values.items()},
        count=dict(count),service=service,curves=curves,selection=selection,costs=costs,comparisons=len(effects),
        positive=sum(row[2]>0 for row in effects.values())),effects


if __name__=='__main__':
    results,effects=report()
    for file,items in [('scores',results),('contrasts',effects)]:
        if '--save' in sys.argv:
            commit_once(path(file),pack(items))
        require(gzip.decompress(path(file).read_bytes())==canonical(items),'stale '+file)
    print(results['count'],results['comparisons'],results['positive'])
