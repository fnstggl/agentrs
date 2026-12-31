"""Read paid evidence and reconstruct held designs without importing a host."""
from collections import Counter
from itertools import product
import gzip
import json
import math
from pathlib import Path
import sys
if __package__:
    from . import setting as s
else:
    import setting as s
require=s.require
KEYS=list(product(s.GROUPS,s.LAWS))


def rawfile(folder,stage,buyer=None):
    return folder/(stage+('-'+buyer if buyer else '')+'.json.gz')


def read(folder,stage,buyer=None):
    payload=gzip.decompress(rawfile(folder,stage,buyer).read_bytes())
    rows=json.loads(payload)
    require(s.canonical(rows)==payload,'canonical')
    require([(r['g'],r['k']) for r in rows]==KEYS,'membership')
    return {(r['g'],r['k']):r for r in rows}


def timing(costs):
    costs=list(costs)
    for c in costs:
        require(all(c[k]>=0 and math.isfinite(c[k]) for k in ['wall','cpu']) and
                type(c['kib']) is int and c['kib']>0,'resource record')
    return dict(cpu=sum(c['cpu'] for c in costs),wall=sum(c['wall'] for c in costs),
        max_cpu=max(c['cpu'] for c in costs),peak_kib=max(c['kib'] for c in costs))


def eligible(c):
    return c['cpu']<=10 and c['kib']<=524288


def check_tape(row):
    d=row['data']
    x,y=d['x'],d['y']
    require(len(x)==len(y)==32 and x[:2]==s.START,'length')
    require(all(type(q) is int and q in (0,1) for q in y),'measured bits')
    require(s.sha([x,y])==row['sha'],'paid commitment')
    require({'1','2','4','8','16','32'}==set(row['bill']),'caps')
    for key,cost in row['bill'].items():
        require(1<=int(key)<=32 and s.tariff(x[:int(key)])==cost,'actions')
    require(row['bill']['32']['actions']<=256 and row['within'] is eligible(row['cost']),'quota')
    require(len(d['events'])==32,'event count')
    for i,event in enumerate(d['events']):
        choice={k:v for k,v in event.items() if k!='prefix'}
        require(event['prefix']==s.sha([x[:i],y[:i],x[i],choice]) and
                0<=event['p']<=1,'forecast commitment')
    require(y==s.replies(row['g'],row['k'],x),'sensor')
    return x,y


def acquisition(rows):
    costs={n:Counter() for n in (16,32)}
    missed=Counter()
    clean=Counter()
    repeats=Counter()
    first=[]
    traces={}
    for (g,k),row in rows.items():
        x,y=check_tape(row)
        traces[g,k]=(x,y)
        for n in costs:
            costs[n].update(s.tariff(x[:n]))
        store=s.site(g,k)
        repeats[k]+=len(x)-len({tuple(w) for w in x})
        z=store.clean(x)
        require(z[:2]==[1,0],'opening feasibility')
        clean[k]+=sum(z)
        missed[k]+=sum(u^store.reverse^a for u,a in zip(y,z))
    for g in s.GROUPS:
        (x,y),(a,b)=(traces[g,k] for k in s.LAWS[-2:])
        i=next((j for j in range(32) if y[j]!=b[j]),32)
        require(i>=2 and x[:i+1]==a[:i+1],'paired behavior')
        first.append(i+1 if i<32 else None)
    return dict(receipts=s.sha(list(rows.values())),bills=costs,feasible=clean,noise=missed,
            paired=first,repeats=repeats,over=sum(not eligible(r['cost']) for r in rows.values()),
            cost=timing(r['cost'] for r in rows.values()))


def pool(folder,tapes):
    rows=read(folder,'goals')
    total=[]
    sentinel=Counter()
    disjoint=[]
    seen=set()
    for g in s.GROUPS:
        purchased={tuple(w) for z in tapes.values() for k in s.LAWS for w in z[g,k]['data']['x']}
        initial,drop,w,retries=s.goals(g,purchased)
        total.append(dict(g=g,unique_paid=len(purchased),excluded=drop,
                redraws=retries,initial=s.sha(initial),final=s.sha(w)))
        disjoint.append(len(set(map(tuple,w))&seen))
        seen.update(map(tuple,w))
        for k in s.LAWS:
            stream=rows[g,k]
            truth=s.site(g,k).prices(w)
            require(stream['digest']==s.sha(w) and
                    stream['purchases']==[tapes[b][g,k_]['sha'] for b in s.BUYERS for k_ in s.LAWS],
                    'goal linkage')
            require(stream['x']==w and stream['initial']==initial and stream['excluded']==drop,
                    'exclusion pool')
            require(truth==stream['truth'] and all(type(t) is int for t in stream['truth']),'truth')
            sentinel[k]+=sum((20-2*t)**2 for t in truth)
    return dict(receipts=s.sha(list(rows.values())),pools=total,duplicates_across_groups=disjoint,
                opposite_q={k:1-v/(256*8*20*20) for k,v in sentinel.items()})


def histories(folder,buyers):
    records={b:read(folder,'tapes',b) for b in buyers}
    paid={b:acquisition(rows) for b,rows in records.items()}
    for b in buyers:
        replay=read(folder,'replay',b)
        for key,row in replay.items():
            require(all(row[q]==records[b][key][q] for q in ('sha','bill')) and
                    row['within'] is eligible(row['cost']),'captured replay')
        paid[b]['replay']=timing(r['cost'] for r in replay.values())
        detail=None
        for stage in ('tapes','replay'):
            raw=(folder/f'{stage}-{b}-setup.json').read_bytes()
            setup=json.loads(raw)
            if detail is None:
                detail=setup[0]['detail']
            require(raw==s.canonical(setup)+b'\n' and setup and
                    all(v['detail']==detail for v in setup),'setup linkage')
            paid[b][stage+'_setup']=dict(count=len(setup),detail=s.sha(detail),
                 **timing(r['cost'] for r in setup))
    goals=pool(folder,records)
    return dict(acquisitions=paid,held=goals)


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('joints')
    print(s.canonical(histories(folder,sys.argv[2:] or s.BUYERS)).decode())
