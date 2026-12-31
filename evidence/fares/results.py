"""Rebuild quality, power and resource tables from paired development units."""
import math
from collections import defaultdict
from .records import (DESIGNS,FIRST,RULES,canonical,commit_once,digest,eligible,pack,
                      path,read,require,total,units)

STAGES=('base','alt')
FAMILY=50000
RADIUS=math.sqrt(2*math.log(2*FAMILY/.05)/8)
REFERENCE='alt.rival'


def mean(v):
    require(len(v)==8,'eight groups')
    return math.fsum(v)/8


def compare(a,b):
    z=[u-v for u,v in zip(a,b,strict=True)]
    x=mean(z)
    return dict(difference_pp=100*x,lower=100*max(-1,x-RADIUS),upper=100*min(1,x+RADIUS),
                wins=sum(t>0 for t in z),losses=sum(t<0 for t in z),pairs=z)


def classify(stage,m,reference=REFERENCE):
    if m.startswith('identity'):
        return 'replay'
    if m=='oracle':
        return 'diagnostic'
    return 'reference' if stage+'.'+m.removesuffix('-cold')==reference else 'competitor'


def check(t,v,r,n):
    require(r['artifact']==v['sha']==digest(v['raw'].encode()) and
            r['prefix']==digest(canonical([t['x'][:n],t['y'][:n]])),'link')
    charge=total(v['cost'],r['fee'])
    require(len(r['features'])==1024 and r['ok']==(t['ok'] and eligible(charge))
            and r['q']==(sum(r['strata'])/2048 if r['ok'] else 0.),'grade')
    return charge


def primary(stages=STAGES,reference=REFERENCE,designs=DESIGNS,extra=None):
    samples=defaultdict(dict)
    money={}
    roles={}
    for b in designs:
        t=read('buy-'+b)
        money[b]=dict(buy=total(*(r['cost'] for r in t.values())),
                      replay=total(*(r['replay'] for r in t.values())))
        for stage in stages:
            f=read(stage+'-'+b)
            a=read('grade-'+stage+'-'+b)
            bills=[]
            heads=[]
            grading=[]
            names={'base':{'old','simple','library','random','consensus','minimum','identity','whole','whole-minimum','pooled-medoid'},
                   'alt':{'rival','peak','medoid'},**(extra or {})}[stage]
            for p in units():
                g,k=p
                z,v,receipt=f[p],a[p],t[p]
                require(v['sha']==z['sha']==receipt['sha']==digest(canonical([receipt['x'],receipt['y']])),
                        'tape')
                grading.append(v['cost'])
                require(set(z['arms'])==names|{m+'-cold'for m in names} and
                        set(v['extras'])==({'oracle'}if stage=='base'else set()),'inventory')
                body=z['arms']|v['extras']
                require(set(v['arms'])==set(body),'missing grade')
                for m,item in body.items():
                    bills.append(item['cost'])
                    key=stage+'.'+m.removesuffix('-cold')
                    grade=v['arms'][m]
                    cold=m.endswith('-cold')
                    roles[key]=classify(stage,m,reference)
                    if cold:
                        require(set(grade)=={'32'},'cold')
                    else:
                        require(set(grade)=={'16','32'} and grade['16']['features']==grade['32']['features'],
                                'freeze')
                    for n,r in grade.items():
                        c=check(receipt,item,r,int(n))
                        heads.append(c)
                        slot='fresh' if cold else n
                        sample=samples[b,k,key,slot]
                        require(g not in sample,'duplicate')
                        sample[g]=r
                        if roles[key]=='replay':
                            orig=v['arms'][m.replace('identity',z['audit'])][n]
                            require(all(r[j]==orig[j]for j in ('artifact','head','features','q')),'audit')
            money[b][stage]=dict(nominal=total(*bills),grading=total(*grading),
                                 grades=len(heads),max_cpu=max(v['cpu']for v in heads),
                                 max_kib=max(v['kib']for v in heads))
    table={}
    for (b,k,key,n),sample in samples.items():
        rows=[sample[g]for g in range(FIRST,FIRST+8)]
        vals=[v['q']for v in rows]
        u=table.setdefault(b,{}).setdefault(k,{}).setdefault(key,{})
        u[n]=dict(mean=mean(vals),scores=vals,solved=sum(v>=.9 for v in vals),
                  failed=sum(not v['ok']for v in rows),hits=sum(v['hits']for v in rows),
                  exact=sum(sum(r['exact'])for r in rows if r['ok']),
                  lengths=[mean([r['strata'][i]/1024 if r['ok'] else 0. for r in rows])
                           for i in range(2)])
    intervals={}
    for b in designs:
        for k in RULES:
            z=table[b][k]
            require(set(z)==set(roles),'complete methods')
            for m,u in z.items():
                for n,row in u.items():
                    for target in (('32','fresh') if n=='fresh' else (n,)):
                        ref=z[reference][target]
                        if m==reference and n==target:
                            continue
                        label='/'.join([b,k,target,m,n])
                        intervals[label]=compare(ref['scores'],row['scores'])
            for other in designs:
                if other==b:
                    continue
                for n in ('16','32','fresh'):
                    intervals['/'.join([b,k,n,'investigation',other])]=compare(
                        z[reference][n]['scores'],table[other][k][reference][n]['scores'])
    require(len(intervals)<=FAMILY and all(v['lower']<=0<=v['upper'] for v in intervals.values()),
            'power')
    ceiling={b:{k:{n:100*(1-table[b][k][reference][n]['mean']) for n in ('16','32','fresh')}for k in RULES}for b in designs}
    return dict(ceiling=ceiling,roles=roles,table=table,cost=money,radius=RADIUS,
                comparisons=len(intervals),grades=sum(len(v) for v in samples.values()),
                failed=sum(not r['ok'] for v in samples.values() for r in v.values())),intervals


if __name__=='__main__':
    z,i=primary()
    commit_once(path('scores'),pack(z))
    commit_once(path('contrasts'),pack(i))
    print(z['grades'],z['failed'],len(i),RADIUS)
