"""Paired development table with all locked frozen and fresh releases."""
from collections import defaultdict
from itertools import combinations
from math import log,sqrt,ceil,fsum
import gzip,sys
from .buyer import BUYERS
from .records import FIRST,LAWS,read,canonical,digest,require,eligible,path,pack,commit_once

FAMILY=50000
RAD=sqrt(2*log(2*FAMILY/.05)/8)


def delta(v,u):
    require(len(v)==len(u)==8,'paired histories')
    group=[x-y for x,y in zip(v,u)]
    d=fsum(group)/8
    return [group,d*100,max(-1,d-RAD)*100,min(1,d+RAD)*100]


def totals(data):
    return dict(n=len(data),cpu=fsum(v['cpu'] for v in data),maximum=max(v['cpu'] for v in data),
        wall=fsum(v['wall'] for v in data),kib=max(v['kib'] for v in data))


def tally(b):
    tapes=read('tapes-'+b)
    again=read('check-'+b)
    charges=defaultdict(list)
    values=defaultdict(list)
    bank=defaultdict(list)
    for i,t in tapes.items():
        require(t['sha']==digest(canonical([t['x'],t['y']]))==again[i]['sha'] and
            again[i]['actions']==0 and again[i]['seal']==digest(canonical({k:z for k,z in t.items()
            if k not in ('g','k','cost')})),'buyer')
        charges['buyer'].append(t['cost'])
        charges['replay'].append(again[i]['cost'])
    for stage in ('fit','learn','preserve'):
        data,grades=read(stage+'-'+b),read('grade-'+stage+'-'+b)
        for i,z in data.items():
            g,k=i
            v=grades[i]
            t=tapes[i]
            require(t['sha']==v['sha']==z['sha'],'join')
            for p,l in z['logs'].items():
                n=int(p)
                require(l['prefix']==digest(canonical([t['x'][:n],t['y'][:n]])),'scope')
                charges[stage+'-all'].append(l['all'])
            out=z['arms'].copy()
            if stage=='fit':
                out['oracle']=v['reference']
            require(v['arms'].keys()==out.keys(),'roster')
            for j,arms in v['arms'].items():
                u=out[j]
                charges[stage+'-eligible'].append(u['cost'])
                require(set(arms)==({'32'} if j.endswith('-cold') else {'16','32'}),'deadlines')
                if '16' in arms:
                    require(arms['16']['test']==arms['32']['test'],'freeze')
                for n,s in arms.items():
                    require(s['artifact']==u['sha'] and s['ok']==(eligible(u['cost']) and
                        eligible(t['cost'],10)) and (s['ok'] or s['q']==0),'grade')
                    charges[stage+'-calibrate'].append(s['cost'])
                    values[k,n,stage+'-'+j].append(s)
            charges[stage+'-execute'].extend(v['execution'].values())
            if stage=='preserve':
                for n,w in v['bank'].items():
                    bank[k+'/'+n].append([w['peak'],w['regret']])
    cells={}
    for (k,n,m),rows in values.items():
        require(len(rows)==8,'count')
        q=[z['q'] for z in rows]
        cells[k,n,m]=dict(group=q,points=100*fsum(q)/8,met=sum(p>=.95 for p in q),
                         failed=sum(not z['ok'] for z in rows),exact=sum(z['exact'] for z in rows),
                         front=fsum(z['front'] for z in rows)/8,tail=fsum(z['tail'] for z in rows)/8,
                         mse=fsum(z['mse'] for z in rows)/8)
    return cells,dict(costs={k:totals(v) for k,v in charges.items()},bank=bank)


def report():
    data={}
    fees={}
    groups=defaultdict(dict)
    other=defaultdict(dict)
    for b in BUYERS:
        d,fees[b]=tally(b)
        for (k,n,m),v in d.items():
            groups[b,k,n][m]=v['group']
            other[k,n,m][b]=v['group']
            data['/'.join((b,k,n,m))]=v
    comparisons=[]
    for label,items in (('solver',groups),('buyer',other)):
        for keys,w in sorted(items.items()):
            for (a,v),(b,u) in combinations(sorted(w.items()),2):
                comparisons.append([label,*keys,a,b,*delta(v,u)])
    require(len(comparisons)<FAMILY and all(v[-2]<=0<=v[-1] for v in comparisons),'family')
    return dict(analyses=comparisons,grades=len(data)*8,arms=data,resources=fees,
            radius=RAD,n_at_04=ceil(2*log(2*FAMILY/.05)/.04**2),failed=sum(v['failed'] for v in data.values()))


if __name__=='__main__':
    r=report()
    if '--save' in sys.argv:
        commit_once(path('paired'),pack(r))
    else:
        require(canonical(r)==gzip.decompress(path('paired').read_bytes()),'table')
    print(r['grades'],len(r['analyses']),r['failed'],r['radius'],r['n_at_04'])
    for k in LAWS:
        for m in ('fit-best','fit-marginal','learn-live','preserve-both','preserve-likelihood'):
            print(k,m,*[round(r['arms']['info/'+k+'/'+n+'/'+m+t]['points'],3)
                        for n,t in (('16',''),('32',''),('32','-cold'))])
