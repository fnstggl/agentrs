"""Crosscheck the five follow-up inquiry archives with the earlier independent readers."""
from collections import Counter
from pathlib import Path
from random import Random
import json
import sys
import numpy as np
from unittest.mock import patch

if __package__:
    from . import verify_written as b
else:
    import verify_written as b

a,p,r,check=b.a,b.p,b.r,b.check
l=a.l
BUYERS=('delayed','short','blind','rotated','split')
NAMES=sorted(a.EXPORTED|set(p.ARMS))
STAGES=('tapes','fits','scores','emitted','written')


def metering(tape,prior):
    d=tape['data']
    x,y=d['x'],d['y']
    g,k=tape['g'],tape['k']
    check(len(x)==len(y)==len(d['events'])==32 and x[:2]==p.v.OPEN and
          all(type(t) is int and t in (0,1) for t in y),'tape size')
    check(x[:6]==prior['x'][:6] and y[:6]==prior['y'][:6],'common inquiry')
    check(d['hash']==r.sha([x,y]) and
          d['prices']=={str(n):r.price(x[:n]) for n in (16,32)},'charge')
    check(d['work']==dict(rule_evaluations=2*p.N*32,late_cells=16*514*1024,
          early_options=10*256,writer_rows=10*513),'inquiry work')
    source=p.v.source(g,k)
    rng=Random(610000+g)
    flips=[int(rng.random()<1/16) for _ in y]
    check(y==[r.inspect(source,w)[1]^h for w,h in zip(x,flips,strict=True)],'reply')
    for n,event in enumerate(d['events']):
        check(event['prefix']==r.sha([x[:n],y[:n],x[n]]),'next question')
        if n<2:
            check(event['opening'],'mandatory')
        elif n<6:
            l.price(event)
        elif n<16:
            u,v=d['events'][n-1]['mass'][2:]
            rev=n in (9,13) and min(u,v)*10>=u+v
            check(event['mode']==(2 if u>=v else 3) and event['offers']==256 and
                  0<=event['conditional']<=1 and event['reverse']==rev and
                  x[n]==[[1,0,event['mask']],[int(rev),1],[int(not rev)]],'role')
        else:
            check(event['offers']==514 and 0<=event['index']<514 and
                  event['p']*1024 in range(1025),'continuation')
    return sum(flips)


def prior(bank,terms,negatives,states,tape,fit,writer):
    d=tape['data']
    errs=np.zeros((2,l.N),np.uint8)
    lib=np.zeros(1028,np.uint8)
    for n,(word,y) in enumerate(zip(d['x'],d['y'],strict=True),1):
        l.table_step(bank,word,y,errs,lib)
        if n not in (16,32):
            continue
        cap=fit['caps'][str(n)]
        post=writer['caps'][str(n)]
        hist,minimum=l.group(n,errs,lib)
        masses=list(map(sum,hist))
        check(d['events'][n-1]['mass']==masses,'posterior endpoint')
        l.verify_choices(bank,cap,n,masses,minimum,errs,lib)
        k=masses.index(max(masses))
        sign=int(hist[k][1]>hist[k][0])
        check([post[t] for t in ('mode','sign','signs','masses')]==[l.LAWS[k],sign,hist[k],masses],
              'common selector')
        mean=np.zeros(79)
        obs=[]
        if k>=2:
            mean=a.coefficients(terms,negatives,errs[k-2],n,masses[k])
            for w,z in zip(d['x'][:n],d['y'][:n],strict=True):
                obs.extend(a.observe(k,sign,w,z))
        state,beta=a.evidence(obs)
        check(post['values']==obs and max(abs(mean-post['mean']))<1e-10 and
              abs(state-post['state']).max()<1e-5,'writer observations')
        a.validate(post,mean,beta,states)


def costs(items):
    stats=[record['cost'] for record in items]
    return dict(cpu=round(sum(x['cpu'] for x in stats),6),wall=round(sum(x['wall'] for x in stats),6),
                slowest=max(x['cpu'] for x in stats),peak=max(x['kib'] for x in stats),
                over=sum(p.over(x) for x in stats))


def summarize(hits):
    packed={}
    for k,rows in hits.items():
        check(len(rows)==8,'group count')
        packed[k]={}
        for name in NAMES:
            matrix=[z[name] for z in rows]
            total=list(map(sum,zip(*matrix)))
            solved=[sum(i>=116 for i in col) for col in zip(*matrix)]
            first=[16 if h>=116 else 32 if q>=116 else 33 for h,q,c in matrix]
            packed[k][name]=[total,solved,first]
    return packed


def run(folder,buyers,load):
    bank=l.Space()
    terms=np.ascontiguousarray(bank.rules.T,dtype=np.int32)
    negatives=(1<<np.array([t[2] for t in l.TRIPLES])[terms]).sum(0,dtype=np.int32)
    home=folder.parent/'work'/'.cache'/'aliases'/'models'
    common=p.read(folder,'tapes','pooled')
    results={}
    for buyer in buyers:
        check(buyer in BUYERS,'buyer')
        config=json.loads((folder/f'setup-{buyer}.json').read_bytes())
        start=json.loads((folder/f'init-{buyer}.json').read_bytes())
        p.over(start)
        ids=a.signatures(folder,config)
        states=a.snapshots(home,ids) if load else None
        stages=[p.read(folder,stage,buyer) for stage in STAGES]
        billed={n:Counter() for n in ('16','32')}
        basic,projected,peak=Counter(),Counter(),Counter()
        hits={law:[] for law in r.KINDS}
        for opening,tape,fit,scores,writer,written in zip(common,*stages,strict=True):
            data=tape['data']
            for n in billed:
                billed[n].update(data['prices'][n])
            prior(bank,terms,negatives,states,tape,fit,writer)
            # Reuse both earlier independent deployment readers unchanged.
            # Replace the old buyer-specific tape check for this context only.
            with patch.object(p,'tape',lambda unit:metering(unit,opening['data'])):
                stats,_=p.case(tape,fit,scores)
                basic.update(stats)
                wrote=b.episode(tape,writer,written,projected,peak)
            for cap in fit['caps'].values():
                basic.update(encoded=sum(len(z.encode()) for z in cap['raw'].values()))
                for name in ('cond_rules','program_lines','proposed','partial','unique_candidates'):
                    basic[name]+=cap['work']['unique' if name=='unique_candidates' else name]
            conventional={arm:[m[key]['hits'] for key in p.LOCK] for arm,m in scores['arms'].items()}
            hits[tape['k']].append({**conventional,**wrote})
        accounting={}
        for name,rows in zip(STAGES,stages,strict=True):
            items=([q['caps'][key] for q in rows for key in ('16','32')]
                   if name in ('fits','emitted') else rows)
            accounting[name]=costs(items)
        result=summarize(hits)
        results[buyer]=dict(prices=billed,conventional=basic,writer=projected,
             peak_graph=peak,clock=accounting,initialization=[start,config['cost']],
             replayed_network_calls=560 if states else 0,source=[r.sha(d) for d in stages],
             totals={k:{n:fields[0] for n,fields in table.items()} for k,table in result.items()},
             series=r.sha(hits),summary=r.sha(result))
    return results


if __name__=='__main__':
    args=[q for q in sys.argv[1:] if q!='--archive-only']
    folder=Path(args[0]) if args else Path('aliases')
    print(r.canonical(run(folder,args[1:] or BUYERS,'--archive-only' not in sys.argv)).decode())
