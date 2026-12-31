"""Verify all report lines and executable triple menus on the acquired histories."""
from math import comb,sqrt,log
from itertools import product
from pathlib import Path
import json
import sys
if __package__:
    from . import meter as m,deployment as d
else:
    import meter as m,deployment as d

check=m.check
HERE=Path(__file__).parent


def triple_menu(folder):
    raw=(folder/'triples_menu.json').read_bytes()
    setup=json.loads((folder/'triples_setup.json').read_bytes())
    check(setup['bytes']==len(raw) and setup['sha256']==m.sha(raw) and
          setup['evaluated_tokens']==setup['evaluated_blocks']*10,'menu source')
    menu=json.loads(raw)
    groups={}
    for kind in m.LAWS[3:]:
        for j in range(1,6):
            tests=menu[kind][str(j)]
            words=[tests['first'],*tests['after'].values()]
            check(all(len(w)==10 and m.legal(w,10) and all(x//16 in [*range(j),6,7,8]
                      for x in w) for w in words),'menu range')
            pool={}
            for v in product(range(6),repeat=3):
                named=list(range(j))+list(v)
                if named!=d.folded(named):
                    continue
                lookup=list(range(6))+list(v)
                a=m.bit_count(tests['first'],kind,lookup)
                b=m.bit_count(tests['after'][str(a)],kind,lookup)
                check(b not in pool.setdefault(a,{}),'unresolved branch')
                pool[a][b]=v
            check(set(map(str,pool))==set(tests['after']),'coverage')
            groups[kind,j]=pool
    fits=m.archive(folder,'triples','triples')
    rows=m.archive(folder,'tapes','triples')
    for row,fit in zip(rows,fits,strict=True):
        x,y=m.evidence(row,'triples')
        ev=row['data']['events']
        check(x[:4]==m.INITIAL+[list(range(1,11)),[15,0]*5] and
              ev[:4]==[dict(index=i,opening=True) for i in range(4)],'basis')
        sign=1 if y[0]>=0 else -1
        ramp=sign*(y[2]-y[0])
        kind='Trend' if ramp<20 else 'Delta' if ramp<38 else 'static'
        for n in (16,32):
            count=0
            comparisons=0
            scripts=0
            labels=[]
            level=0
            if kind=='static':
                for j in range(4,n):
                    check(x[j]==[(2*(j-4) if j<12 else 15*(j%2))]*10 and
                          ev[j]==dict(index=j,static=True),'constant sequence')
                losses=d.controls(x[:n],y[:n])
                level=losses.index(min(losses))
                law='Level' if level else 'Raw' if y[0]>=0 else 'Reverse'
            else:
                law=kind
                scale=max(.9,min(1.1,sign*(y[3]-y[0])/(90 if law=='Delta' else 108)))
                labels=[0]
                for step in range(4,min(n,28),2):
                    j=min(5,len(set(labels)))
                    slots=list(range(len(labels),len(labels)+3))
                    slots[-1]%=36
                    indices={a:labels.index(a) for a in range(j)}
                    indices.update(enumerate(slots,6))
                    pool=groups[kind,j]
                    p=menu[kind][str(j)]
                    script=p['first']
                    for h in range(2):
                        i=step+h
                        check(x[i]==[indices[a//16]*16+a%16 for a in script],'script action')
                        size=len(pool) if h else sum(map(len,pool.values()))
                        check(ev[i]==dict(index=i,step=h,known=j,law=kind,scale=scale,
                                          candidates=size,forecast=sorted(pool)),'script event')
                        count+=size
                        comparisons+=len(pool)
                        scripts+=1
                        nearest=min(sorted(pool),key=lambda v:abs(y[i]-y[0]-sign*scale*v))
                        pool=pool[nearest]
                        if not h:
                            script=p['after'][str(nearest)]
                    labels.extend(a for i,a in zip(slots,pool) if i)
                if n==32:
                    check(x[28:]==[x[3],[],x[3],x[3]] and
                          ev[28:]==[dict(index=i,reference=True) for i in range(28,32)],'repeat')
            free=m.NORMAL.copy()
            kept=[]
            for tag in labels:
                if tag in free:
                    free.remove(tag)
                    kept.append(tag)
                else:
                    kept.append(None)
            out=[free.pop(0) if v is None else v for v in kept]+free
            part=fit['caps'][str(n)]
            model=part['models']['triples']
            check((model['kind'],model['v'],model['level'])==(law,out,level),'menu selection')
            price=m.tariff(x[:n])
            bill=dict(scripts=scripts,simulations=count,simulated_tokens=10*count,comparisons=comparisons,
                 static_fits=0,static_tokens=0,records=price['records'],actions=price['actions'],
                 field_settings=price['fields'])
            if n==32:
                check(row['data']['work']==dict(bill,blocks=32),'purchase costs')
            if kind=='static':
                bill.update(static_fits=16,static_tokens=16*price['records'])
            check(part['bill']==dict(bill,replayed=n,groups_estimated=len(labels)),'solution costs')
    return dict(sha=m.sha(raw),cases=len(rows),scripts=sum(1+len(pool) for pool in groups.values()),
                triples=sum(sum(map(len,pool.values())) for pool in groups.values()))


def read(folder):
    def combine(name):
        return {k:v for suffix in ('','_triples')
                for k,v in json.loads((HERE/(name+suffix+'.json')).read_bytes()).items()}
    reader=combine('meter')
    records=combine('deployment')
    path=folder/'result.json'
    report=json.loads(path.read_bytes())
    all_scores=report['summary']
    names=[]
    sources={}
    def load(arm,buyer):
        file=folder/f'{arm}-{buyer}.json.gz'
        sources[file.name]=m.sha(file.read_bytes())
        return m.archive(folder,arm,buyer)
    for b,receipt in reader.items():
        x,oracle=load('tapes',b),load('grade-oracle',b)
        t=report['clocks'][b]
        check([m.sha(x),m.sha(oracle)]==receipt['archives'] and report['oracle'][b]==receipt['hits']
              and receipt['cost']==t['buy'] and receipt['oracle']==t['oracle'] and
              t['actions']==receipt['charges']['32']['actions'],'oracle')
        for key,r in records.items():
            arm,buyer=key.split('-')
            if buyer!=b:
                continue
            fits=load(arm,b)
            grades=load('grade-'+arm,b)
            check(list(map(m.sha,(x,fits,grades)))==r['archives'] and
                  t[arm]==dict(fit=r['fit'],grade=r['grade']),'stage')
            for method,summary in r['summary'].items():
                tag=b+'-'+method
                names.append(tag)
                for k,metrics in summary.items():
                    s=all_scores[tag][k]
                    first=[[a or 0,h or 0] for a,h in zip(s['freeze']['first'],s['reopen']['first'])]
                    check(m.sha(s['by_group'])==metrics['groups'] and s['hits']==metrics['hits'] and
                          s['solved']==metrics['solved'] and s['failed']==metrics['over'] and
                          m.sha(first)==metrics['first'] and s['absolute']==metrics['mean_error'] and
                          [s[z]['capped'] for z in ('freeze','reopen')]==metrics['capped'] and
                          [s[z]['censored'] for z in ('freeze','reopen')]==metrics['censored'],'totals')
                    p=[(a-h)*100/1024 for a,h in zip(s['hits'],all_scores['challenge-challenge'][k]['hits'])]
                    check(max(abs(a-h) for a,h in zip(p,report['points_minus_challenge'][tag][k]))<1e-10,
                          'contrast')
                    if k in m.LAWS[:3]:
                        continue
                    traces=[]
                    for fit,z,ori in zip(fits,grades,oracle,strict=True):
                        if fit['k']!=k:
                            continue
                        truth=m.world(fit['g'],k)['v']
                        actual=ori['caps']['32']['values']
                        profiles=[]
                        agreements=[]
                        for cap in ('16','32'):
                            model=fit['caps'][cap]['models'][method]
                            mode=model['kind']
                            overlap=(90-d.distance(truth,model['v'])//2) if mode in m.LAWS[3:] else None
                            profiles.append(dict(mode=mode,right=k==mode,shared=overlap,
                                                 exact=(mode==k and overlap==90)))
                        for cap,n in zip(d.CAPS,(16,32,32)):
                            seq=z['caps'][cap][method]['values']
                            agreements.append([sum(a==h for a,h in zip(actual[:n],seq[:n])),
                                               sum(a==h for a,h in zip(actual[32:],seq[n:]))])
                        traces.append(dict(profiles=profiles,agreements=agreements))
                    check(traces==report['decisions'][tag][k],'membership')
    n=len(names)
    comparisons=5*(comb(n,2)+comb(2*n,2))
    r=sqrt(2*log(40*comparisons)/8)
    check(n==report['methods'] and set(names)==set(all_scores) and comparisons==report['M'] and
          report['radius']==r and report['sources']==sources,'comparison count')
    return dict(report=m.sha(path.read_bytes()),methods=n,contrasts=comparisons,radius=r,
                files=len(sources),triples=triple_menu(folder))


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('bitcost')
    print(m.canonical(read(folder)).decode())
