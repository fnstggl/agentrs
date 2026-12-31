"""Verify structured actions, accounting and observable posterior diagnostics."""
from collections import Counter
from functools import lru_cache
from itertools import groupby,product
from math import erfc,exp,log,sqrt,pi,isfinite
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import check_orders as v
else:
    import check_orders as v

check=v.check


def columns(words,blocks):
    rows=[]
    for i,(a,b) in enumerate(words):
        pair=list(zip(a,b,strict=True))
        column=len(set(b))==1
        if i<2:
            rows.append((False,[(0,0,1)] if i else []))
            continue
        check(len(a)==6 and (column or len(set(a))==1),'repeated side')
        if blocks:
            grouped=[(*pair[0],1),(*pair[1],2),(*pair[3],3)]
        else:
            grouped=[(*u,len(list(r))) for u,r in groupby(pair)]
            check(len(set(pair))==3,'distinct operands')
        check(sorted(m for u,t,m in grouped)==[1,2,3] and
              [(u,t) for u,t,m in grouped for _ in range(m)]==pair,'multiplicities')
        rows.append((column,grouped))
    return rows


def decode(k,rule,rows):
    out=[]
    for column,parts in rows:
        n=0
        for a,b,m in parts:
            code=(a^255)+(b<<8)
            value=sum(w*(1 if code>>i&1 else -1) for i,w in enumerate(rule[0]+rule[1]))
            if value>=0:
                n+=m
            elif column and k=='Queue':
                break
        out.append(n)
    return out


def interval(location,sd,lo,hi):
    a=(location-lo)/(sd*sqrt(2))
    b=(hi-location)/(sd*sqrt(2))
    mass=.5*(erfc(-a)-erfc(b) if a<=0 else erfc(-b)-erfc(a))
    if mass>1e-200:
        return log(mass)
    t=-min(a,b)
    return -t*t-log(1+t)-1.2655


def score(t,y):
    # Profile the two means directly, then apply the same approximate
    # Gaussian truncation factors as the registered estimator.
    n=len(y)
    x0=sum(t)/n
    y0=sum(y)/n
    var=sum((u-x0)**2 for u in t)
    if not var:
        return -.5*sum((v-y0)**2 for v in y)/(.18**2)-.5*log(n)
    slope=sum((u-x0)*(z-y0) for u,z in zip(t,y))/var
    b=y0-slope*x0
    resid=sum((z-b-slope*u)**2 for u,z in zip(t,y))
    ds=.18/sqrt(var)
    db=.18*sqrt(1/n+x0*x0/var)
    return (-.5*resid/.18**2+log(sqrt(2*pi/n)*ds)
            +interval(slope,ds,2,3)+interval(b,db,6,10))


@lru_cache(None)
def first(seed):
    z=np.random.RandomState(seed).randint(2**32,size=132000,dtype=np.uint64)*129
    w=(z[(z%(1<<32))>=2**32%129]>>32)[:131072].astype(np.int64).reshape(2,4096,2,8)-64
    # The opening compares signed scores at bytes zero and zero.
    return ((w[:,:,0].sum(2)>=w[:,:,1].sum(2)).sum(1)/4096).tolist()


def opening(y):
    same=score([0,1],y)
    none=score([0,0],y)
    m=max(same,none)
    a,b=exp(same-m),exp(none-m)
    probs=[2*a,a,*[p*a+(1-p)*b for p in first(779137)]]
    return np.array(probs)/sum(probs)


def static(words):
    rules=[(0,0),*product(range(1,8),repeat=2)]
    return [[sum((a>>i&1)<=(b>>j&1) for a,b in zip(*w)) for w in words] for i,j in rules]


def gap(y,table,saved):
    check(len(saved)==4 and min(saved)>=0 and abs(sum(saved)-1)<=1e-9,'masses')
    if saved[0]+saved[1]<1e-200:
        return 0.,0
    logs=[score(x[:len(y)],y) for x in table]
    z=max(logs)
    base=2*exp(logs[0]-z)
    others=sum(exp(t-z) for t in logs[1:])/49
    cond=base/(base+others)
    return abs(cond-saved[0]/(saved[0]+saved[1])),1


def particles(w,n,buy):
    k=32 if buy else 44
    check(w['observations']==n and w['particles_per_law']==4096 and w['steps_per_particle']==k
          and not w['complete'],'sample')
    check(w['likelihoods']==8242*n and w['resampled']==8192*max(0,n-1)
          and 2*max(0,n-1)<=w['parents']<=w['resampled'],'resample')
    check(w['lines']==w['resampled']*k and
          0<=w['moves']<=w['proposals']-w['ambiguous_rejects']<=w['lines'] and
          0<=w['ambiguous_rejects']<=w['proposals']<=6*w['lines'],'proposal')


def buying(record,table,y):
    d=record['data']
    o=d['events']
    x=d['x']
    check(len(o)==32 and len(set(map(v.canonical,x)))==32,'unique actions')
    previous=0
    worst=0.
    diagnostics=0
    for j,e in enumerate(o):
        p=e['before']
        particles(p,j,True)
        m=max(j-1,0)
        if j<2:
            check(e['opening'],'open')
        else:
            error,n=gap(y[:j],table,e['masses'])
            worst=max(worst,error)
            diagnostics+=n
            check(96<=e['unique']<=3712 and isfinite(e['score']) and
                  0<=e['score']<10,'entropy diagnostics')
        check(p['draws']==m*1536 and p['offered']==m*3712 and
              previous<=p['skipped']<=p['offered'],'coarse offers')
        previous=p['skipped']
        tested=p['offered']-p['skipped']
        check(p['entropy']==tested+96*m and
              p['design_predictions']==tested*256+96*m*1536,'entropy work')
    final=d['work']
    particles(final,32,True)
    for key in ('draws','offered','skipped','design_predictions','entropy','truths'):
        check(final[key]==o[-1]['before'][key],'freeze menu')
    initial=max(abs(opening(y[:2])-o[2]['masses']))
    return worst,diagnostics,float(initial)


def decision(b,n):
    particles(b,n,False)
    check(b['draws']==1024 and b['truths']==b['total']==1280*1024 and
          b['planned']==1280*b['head_fits'] and 0<=b['hits']<=b['total'],'proxy')
    launches=sum(m>=1e-6 for m in b['masses'][2:])
    check(b['candidates']==50+291*launches+b['valid_edits'] and
          b['candidates']==b['duplicates']+b['head_fits'],'offers')
    check(0<=b['valid_edits']<=b['edits']<=960 and b['edits']%64==0 and
          b['offered']==b['skipped']==b['design_predictions']==0,'edits')


def audit(folder,arm,buyer):
    rows=v.archive(folder,'tapes',buyer)
    locked=v.archive(folder,arm,buyer)
    total=Counter()
    worst=0.
    initial=0.
    for row,f in zip(rows,locked,strict=True):
        x,r=v.evidence(row,buyer)
        y=[t if r[0]>=0 else -t for t in r]
        cases=columns(x,buyer=='blocks')
        table=static(x)
        total['repeated_splits']+=sum(len({(a,b) for a,b,t in z})<len(z) for column,z in cases)
        if buyer=='challenge':
            err,valid,start=buying(row,table,y)
            initial=max(initial,start)
            worst=max(worst,err)
            total.update(static_checks=valid,logged_menus=30)
            for key in ('likelihoods','lines','design_predictions','entropy','moves','offered','skipped'):
                total['buy_'+key]+=row['data']['work'][key]
        for n in (16,32):
            z=f['caps'][str(n)]
            b=z['bill']
            decision(b,n)
            err,valid=gap(y[:n],table,b['masses'])
            worst=max(worst,err)
            m=z['models'][arm]
            check(m['loss'] is None,'no separate score')
            check(decode(m['kind'],m['v'],cases[:n])==v.count(m['kind'],m['v'],x[:n]),'tally')
            total.update(static_checks=valid,selected_words=n)
            for key in ('likelihoods','lines','planned','truths','head_fits','moves','duplicates'):
                total['fit_'+key]+=b[key]
    check(initial<1e-9 and worst<1e-7,'observable posterior')
    return dict(counters=total,static_error=worst,opening_error=initial,sources=[v.sha(rows),v.sha(locked)])


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('allot')
    pairs=sys.argv[2:] or ['paired-blocks','challenge-challenge']
    print(v.canonical({pair:audit(folder,*pair.split('-')) for pair in pairs}).decode())
