"""Join all paid prefixes, deployed programs, service-free costs and paired outcomes."""
from collections import defaultdict
from itertools import combinations
from math import fsum,ceil,log
import gzip,json
from gauge.results import delta,totals,FAMILY,RAD
from .records import (read,path,pack,commit_once,canonical,digest,require,total,eligible,
                      RULES,DESIGNS,FIRST)

ARMS={
    'base':'old library random minimum posterior identity',
    'challenge':'medoid project',
    'restrict':'conditioned restricted',
    'contact':'stationary none paid random learned identity cut sham restore zero early middle exchange marginal',
    'assembly':'learned learned-paid all identity exchange exchange-paid marginal marginal-paid paid random',
    'revised':'learned identity learned-paid marginal marginal-paid exchange exchange-paid cut sham restore'}
LIVE=('contact.learned','assembly.learned','revised.learned')
GROUPS=list(range(FIRST,FIRST+8))


def save(name,data):
    if path(name).exists():
        require(gzip.decompress(path(name).read_bytes())==canonical(data),'changed result')
    else:
        commit_once(path(name),pack(data))


def analyze():
    files={}
    costs=defaultdict(list)
    actual=defaultdict(dict)
    shifts=defaultdict(int)
    misses=0
    peak=[]
    def load(name):
        files[name]=digest(path(name).read_bytes())
        return read(name)
    for buyer in DESIGNS:
        tapes=load('buy-'+buyer)
        for i,t in tapes.items():
            require(t['sha']==digest(canonical([t['x'],t['y']])) and t['ok']==eligible(t['cost'])
                    and t['resets']==t['sites']==t['replies']==32 and t['broadcasts']==160
                    and t['moves']==256 and t['extra_moves']==0,'acquisition')
            costs['buyer/'+buyer].append(t['cost'])
            costs['replay/'+buyer].append(t['replay'])
        for stage,names in ARMS.items():
            fits=load(stage+'-'+buyer)
            marks=load('grade-'+stage+'-'+buyer)
            roster={m+f for m in names.split() for f in ('','-cold')}
            for i,z in marks.items():
                g,k=i
                v=fits[i]
                t=tapes[i]
                require(t['sha']==z['sha']==v['sha'] and set(v['arms'])==roster and
                        set(z['extras'])==({'oracle'} if stage=='base' else set()) and
                        set(z['arms'])==roster|set(z['extras']),'membership')
                costs[stage+'/grading'].append(z['cost'])
                for m,f in (v['arms']|z['extras']).items():
                    key=stage+'.'+m
                    costs[stage+('/oracle' if m=='oracle'else '/fit')].append(f['cost'])
                    q=z['arms'][m]
                    start=32 if m.endswith('-cold') else 16
                    require(set(q)==({'32'} if start==32 else {'16','32'}),'budget')
                    if m!='oracle':
                        require(f['prefix']==q[str(start)]['prefix'],'fit input')
                    if start==16:
                        require(q['16']['feature']==q['32']['feature'],'frozen')
                        shifts[stage]+=int(q['16']['head']!=q['32']['head'])
                    for n,r in q.items():
                        a=total(f['cost'],r['fee'])
                        b=int(n)
                        ok=t['ok'] and eligible(a)
                        require(r['prefix']==digest(canonical([t['x'][:b],t['y'][:b]])) and
                                r['artifact']==f['sha']==digest(f['raw'].encode()) and
                                r['ok']==ok and r['q']==(sum(r['strata'])/256 if ok else 0.),
                                'deployment')
                        if m.startswith(('identity','restore','sham')):
                            src=m.split('-')[0]
                            other=z['arms'][m.replace(src,v['audit'])][n]
                            require(r['prediction']==other['prediction'] and
                                    (src=='sham' or r['artifact']==other['artifact']),'integrity')
                        misses+=int(not ok)
                        actual[buyer,k,n,key][g]=r
                        costs[stage+'/heads'].append(r['fee'])
                        costs[stage+'/execution'].append(r['execution'])
                        peak.append(a)
    units=defaultdict(dict)
    table=defaultdict(dict)
    for (b,k,n,m),d in actual.items():
        require(sorted(d)==GROUPS,'groups')
        label='/'.join((b,k,n))
        a=[d[g]['q'] for g in GROUPS]
        units[label][m]=a
        table[label][m]=dict(percent=100*fsum(a)/8,perfect=a.count(1.),
                       strata=[100*fsum(z['strata'][j] if z['ok'] else 0 for z in d.values())/1024
                               for j in (0,1)])
    effects={}
    def compare(label,a,b):
        effects[label]=delta(a,b)
    for k in RULES:
        for n in ('16','32'):
            end='/'+k+'/'+n
            for m in units[DESIGNS[0]+end]:
                matrix=[units[b+end][m] for b in DESIGNS]
                units['average'+end][m]=[fsum(s)/len(s) for s in zip(*matrix,strict=True)]
                if m in LIVE+('challenge.project','base.posterior','challenge.medoid'):
                    for a,b in combinations(DESIGNS,2):
                        compare('buyer'+end+'/'+m+'/'+a+'/'+b,units[a+end][m],units[b+end][m])
    for label,d in units.items():
        for m in LIVE:
            for j in sorted(d):
                if m!=j and all('.'+s not in j for s in ('oracle','identity')):
                    compare(label+'/'+m+'/'+j,d[m],d[j])
        for s in ('contact','revised'):
            for a,b in [('sham','cut'),('cut','base.library'),('learned','sham')]:
                key=s+'.'+a
                rival=b if '.' in b else s+'.'+b
                compare(label+'/'+key+'/'+rival,d[key],d[rival])
        for a,b in [('assembly.learned-paid','assembly.paid'),
                    ('revised.learned-paid','assembly.learned-paid'),
                    ('revised.learned-paid','assembly.paid')]:
            compare(label+'/'+a+'/'+b,d[a],d[b])
    require(len(effects)<=FAMILY,'allocation')
    return dict(files=files,units=units,table=table,changes=shifts,grades=len(peak),
                misses=misses,peak=totals(peak),costs={k:totals(v) for k,v in costs.items()},
                radius=100*RAD,comparisons=len(effects),groups_needed=ceil(2*log(2*FAMILY/.05)*400),
                excludes_zero=sum(l>0 or h<0 for x,m,l,h in effects.values())),effects


if __name__=='__main__':
    a,e=analyze()
    save('scores',a)
    save('contrasts',e)
    print({k:v for k,v in a.items() if k not in ('files','table','units','costs')})
