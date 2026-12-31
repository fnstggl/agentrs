"""Reconstruct the public schedules, generated goals and paid responses."""
from collections import Counter
from random import Random
from pathlib import Path
import sys
if __package__:
    from . import telemetry_source as s
else:
    import telemetry_source as s
require=s.require


def select(r,count):
    pool=list(range(16))
    for _ in range(count):
        i=r.randrange(len(pool))
        yield 1<<pool[i]
        pool[i]=pool[-1]
        pool.pop()


def fixed(name):
    rng=Random(365100+s.BUYERS.index(name))
    batch=list(s.OPEN)
    if name=='cover':
        bank=s.PAIRS.copy()
        for j in range(119,0,-1):
            a=rng.randint(0,j)
            bank[j],bank[a]=bank[a],bank[j]
        for i in range(0,120,4):
            batch.append([n for mask in bank[i:i+4] for n in (mask,0)])
    else:
        require(name in ('blind','mixed'),'fixed menu')
        for i in range(30):
            if name=='mixed' and i%3==0:
                row=list(select(rng,8))
            elif name=='mixed' and i%3==2:
                row=[n for _ in range(4) for n in (sum(select(rng,4)),0)]
            else:
                row=[]
                state=0
                for _ in range(8):
                    state^=sum(select(rng,3))
                    row.append(state)
            batch.append(row)
    return batch


def first(left,right):
    for i,(a,b) in enumerate(zip(left,right,strict=True)):
        for j,(p,q) in enumerate(zip(a,b,strict=True)):
            if p!=q:
                return [i+1,j+1]
    return None


def verify(t):
    x,y=t['x'],t['y']
    require(len(x)==len(y)==32 and t['sha']==s.sha([x,y]),'paid data')
    require(all(type(a) is list and len(a)==8 and
            all(type(v) is int and v in (0,1) for v in a) for a in y),'reply shape')
    require(t['prices']=={str(n):s.tariff(x[:n]) for n in (16,32)},'prices')
    require(y==s.noisy(t['g'],t['k'],x),'sensor replay')
    return x,y


def goals(folder):
    records=s.read(folder,'goals')
    outcomes=[]
    held=Counter()
    sent=Counter()
    for g in s.GROUPS:
        words=s.goals(g)
        for name in s.CASES:
            r=records[g,name]
            s.valid(r['x'],24)
            site=s.instance(g,name)
            require(r['x']==words and site.prices(words)==r['p'] and
                    all(type(v) is int for v in s.flatten(r['p'])),'held targets')
            bits=site.clean(words)
            held[name]+=sum(s.flatten(bits))
            sent[name]+=float(s.score_worst(s.flatten(r['p'])))
        active,selective=(s.instance(g,k) for k in ('Adjacent','Posted'))
        require(active.edges==selective.edges and (active.off,active.on)==(selective.off,selective.on),
                'matched logger')
        x=active.clean(words)
        y=selective.clean(words)
        counts=[sum(u!=v for p,q in zip(x[j:j+64],y[j:j+64]) for u,v in zip(p,q)) for j in (0,64)]
        outcomes.append(dict(g=g,orders=s.sha(words),different=counts))
    return dict(digest=s.sha(list(records.values())),groups=outcomes,events=held,
                sentinel={k:v/8 for k,v in sent.items()},frames=len(records)*128*24,
                cost=s.timing(r['cost'] for r in records.values()))


def audit(folder,buyer):
    rows=s.read(folder,'tapes-'+buyer)
    orders=fixed(buyer) if buyer in s.BUYERS[:3] else None
    sensors=Counter()
    copies=Counter()
    positives=Counter()
    bills={cap:Counter() for cap in ('16','32')}
    prefixes={}
    repeated=0
    for (g,k),r in rows.items():
        x,y=verify(r)
        if orders:
            require(x==orders and r['log']==[],'fixed plan')
        else:
            require(len(r['log'])==30,'dependent choices')
            for i,decision in enumerate(r['log'],2):
                require(s.sha([x[:i],y[:i],x[i],decision['work']])==decision['before'],
                        'prior commitment')
                pre=s.sha([x[:i],y[:i]])
                repeated+=int(pre in prefixes)
                require(prefixes.setdefault(pre,x[i])==x[i],'same prefix')
        site=s.instance(g,k)
        z=site.clean(x)
        require(z[:2]==[[0]*8,[1]*8],'opening')
        sensors[k]+=sum(v^w^int(site.on<site.off) for v,w in zip(s.flatten(y),s.flatten(z)))
        positives[k]+=sum(s.flatten(z))
        copies[k]+=len(x)-len(set(map(tuple,x)))
        for cap,bill in bills.items():
            bill.update(r['prices'][cap])
    splits=[]
    for g in s.GROUPS:
        l,r=rows[g,'Adjacent'],rows[g,'Posted']
        clean=[s.instance(g,k).clean(rows[g,k]['x']) for k in ('Adjacent','Posted')]
        physical=first(*clean)
        visible=first(l['y'],r['y'])
        through=32 if visible is None else visible[0]
        require(l['x'][:through]==r['x'][:through] and l['y'][:2]==r['y'][:2],'paired chronology')
        if visible:
            require(physical is not None and physical<=visible and visible[0]>=3,'first information')
        if buyer=='cover':
            require(visible is None and physical is None,'policy blindness')
        splits.append(dict(g=g,clean=physical,displayed=visible))
    return dict(digest=s.sha(list(rows.values())),prices=bills,replies=256*len(rows),
           first=splits,noise=sensors,repeated_traces=copies,events=positives,
           duplicate_choices=repeated,eligibility_failures=sum(not s.eligible(t['cost'],10)
                  for t in rows.values()),cost=s.timing(t['cost'] for t in rows.values()))


if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('telemetry')
    print(s.canonical(dict(held=goals(root),paid={b:audit(root,b)
              for b in sys.argv[2:] or s.BUYERS})).decode())
