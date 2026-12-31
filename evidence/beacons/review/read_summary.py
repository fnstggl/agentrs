"""Reconstruct beacon aggregates and every registered effect from individual grades."""
import argparse
from collections import Counter,defaultdict
import gzip
from itertools import combinations
import math
from pathlib import Path
if __package__:
    from . import read_math as m
else:
    import read_math as m

check=m.check
FAMILY=50000
R=math.sqrt(2*math.log(2*FAMILY/.05)/8)


def compare(a,b):
    check(len(a)==len(b)==8,'group count')
    pairs=[v-w for v,w in zip(a,b)]
    avg=math.fsum(pairs)/8
    return [pairs,avg*100,100*max(avg-R,-1),100*min(avg+R,1)]


def report(root):
    work=defaultdict(list)
    sets=defaultdict(lambda:defaultdict(list))
    counts=Counter()
    cpu=defaultdict(lambda:defaultdict(list))
    storage=defaultdict(int)
    for buyer,stage in [(k,v) for k in m.BUYERS for v in ('base','challenge')]+[('service','')]:
        served=buyer=='service'
        if served:
            cases=zip(*(m.read(root,v) for v in ('service','grade-service')),strict=True)
        else:
            cases=zip(*(m.read(root,v+'-'+buyer) for v in (stage,'grade-'+stage,'buy','check')),strict=True)
        for fit,rows,*extra in cases:
            if not served:
                if stage=='base':
                    for key,x in zip(('buy','replay'),extra):
                        work[buyer+'/'+key].append(x['cost'])
                work[buyer+'/'+stage+'-grader'].append(rows['cost'])
                for a,brief in (fit['arms']|rows['extras']).items():
                    work[buyer+'/'+a].append(brief['cost'])
            k=rows['k']
            for arm,schedule in rows['arms'].items():
                for point,row in schedule.items():
                    name='/'.join((buyer,k,point))
                    bucket=sets[name][arm]
                    check(rows['g']==m.START+len(bucket),'paired order')
                    a=int(row['error'][:1536],16)
                    b=int(row['error'][1536:],16)
                    err=a.bit_count()+4*b.bit_count()
                    check(len(row['error'])==3072 and a&b==0 and err==row['sse'] and
                          6144-(a|b).bit_count()==row['hits'] and
                          row['q']==(1-err/24576 if row['ok'] else 0.),'quality')
                    bucket.append(row)
                    counts[buyer]+=1
                    work[buyer+'/head'].append(row['fee'])
                    work[buyer+'/execution'].append(row['execution'])
                    if served:
                        state=fit['methods'][arm][point]['storage']
                        storage[arm]=max(state,storage[arm])
                        work['service/'+arm+'/'+point].append(row['cumulative'])
                        if point=='32':
                            cpu[k][arm].append(row['cumulative']['cpu'])
    fees={}
    for k,bills in work.items():
        fees[k]=dict(n=len(bills),cpu=math.fsum(b['cpu'] for b in bills),
            maximum=max(b['cpu'] for b in bills),wall=math.fsum(b['wall'] for b in bills),
            kib=max(b['kib'] for b in bills))
    measures={}
    scores={}
    effects={}
    for group,batches in sets.items():
        cells={}
        samples={}
        for arm,rows in batches.items():
            check(len(rows)==8,'incomplete')
            z=tuple(r['q'] for r in rows)
            cells[arm]=dict(percent=math.fsum(z)*100/8,perfect=z.count(1.),
                met=sum(s>=.95 for s in z),floor=sum(r['floor'] for r in rows),
                failed=sum(not r['ok'] for r in rows),tail=(1-sum(r['tail'] for r in rows)/49152)*100,
                relaxed=sum(r['relaxed'] for r in rows),
                neutral=sum(r['neutral'] for r in rows)*100/49152,
                directions=sum(r['hits'] for r in rows)*100/49152,
                exact=sum(r['exact'] for r in rows)*100/2048)
            samples[arm]=z
        measures[group]=cells
        scores[group]=samples
        for a,b in combinations(sorted(k for k in cells if k!='oracle'),2):
            effects[group+'/'+a+'/'+b]=compare(samples[a],samples[b])
    for a,b in combinations(m.BUYERS,2):
        for k in m.LAWS:
            for n in ('16','32'):
                u,v=(scores['/'.join((buyer,k,n))] for buyer in (a,b))
                for method in set(u)&set(v):
                    if method!='oracle':
                        effects['/'.join(('buyer',k,n,method,a,b))]=compare(u[method],v[method])
    for k,arms in cpu.items():
        capped={a:[min(1,z/5) for z in values] for a,values in arms.items()}
        for a in ('fresh','cache'):
            effects[f'cpu/{k}/{a}/increment']=compare([s*.8 for s in capped[a]],capped['increment'])
    nonzero=sum(e[2]>0 or e[3]<0 for e in effects.values())
    check(len(effects)<=FAMILY,'family')
    answer=dict(quality=measures,units=scores,counts=counts,max_storage=storage,costs=fees,
           tests=len(effects),excludes_zero=nonzero,halfwidth=R*100,
           width_target=math.ceil(2*math.log(2*FAMILY/.05)*256))
    for fn,actual in [('scores',answer),('contrasts',effects)]:
        expected=gzip.decompress((root/(fn+'.json.gz')).read_bytes())
        check(m.pack(actual)==expected,fn)
    return dict(rows=counts,groups=len(scores),series=sum(map(len,scores.values())),
        contrasts=Counter(key.split('/')[0] for key in effects),fees=len(fees),
        tests=len(effects),excludes_zero=nonzero,halfwidth=100*R,
        scores=m.sig(answer),effects=m.sig(effects))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    print(m.pack(report(ap.parse_args().root)).decode())
