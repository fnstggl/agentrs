"""Rebuild development tables and conservative simultaneous screens from compact records."""
from collections import defaultdict
import json
from math import factorial
import numpy as np
from interlock.gate import interval
from lab.graph import check
from work.route import canonical,digest
from .challenge import records
from .host import GROUPS,KINDS

POLICIES=('live','blind','adaptive','special')
EXPECTED=[(h,k) for h in GROUPS for k in KINDS]


def index(name):
    r=records(name)
    check([(x['group'],x['kind']) for x in r]==EXPECTED)
    return dict(zip(EXPECTED,r))


def sample():
    # Exact resampling distribution on the eight paired generator groups.
    def multisets(n,d):
        if d==1:
            yield [n]
        else:
            for i in range(n+1):
                for a in multisets(n-i,d-1):
                    yield [i]+a
    matrix=np.array(list(multisets(8,8)))
    weights=factorial(8)//np.prod(np.array([factorial(i) for i in range(9)])[matrix],1)
    check(weights.sum()==8**8)
    return matrix,weights


def inference(pairs):
    matrix,w=sample()
    results={}
    for name,x in sorted(pairs.items()):
        check(len(x)==8)
        a=np.array(x)
        mean,lo,hi=interval(a,len(pairs))
        # Pointwise bootstrap is descriptive. Never infer zero uncertainty from
        # a degenerate sample. Promotion would require fresh, locked panels.
        bs=None
        if np.ptp(a)>0:
            draws=matrix@a/8
            order=np.argsort(draws)
            qs=np.searchsorted(np.cumsum(w[order]),[.025*8**8,.975*8**8])
            bs=draws[order[qs]].tolist()
        results[name]=[[round(100*v,5) for v in (mean,lo,hi)],
                       [round(100*v,5) for v in bs] if bs else None]
    return results


def tally(rows,fn):
    totals=defaultdict(int)
    for row in rows:
        z=fn(row)
        if totals:
            check(z.keys()==totals.keys())
        for j,n in z.items():
            totals[j]+=n
    return dict(totals)


def scorecard():
    alt=records('addition')
    check([(r['policy'],r['group'],r['kind']) for r in alt]==
        [(b,h,k) for b in POLICIES for h,k in EXPECTED])
    extra={(r['policy'],r['group'],r['kind']):r for r in alt}
    buyers={b:index('study-'+b) for b in POLICIES}
    phases={'original':buyers['live'],'conditional':index('compress'),'posterior':index('posterior')}
    tables={}
    pairs={}
    for b,cases in buyers.items():
        for k in KINDS:
            for cap in ('16','32'):
                units={}
                for h in GROUPS:
                    r=cases[h,k]
                    z=extra[b,h,k]
                    check(z['paid']==digest(canonical(r['paid'])))
                    values=r['caps'][cap]['score'].copy()
                    for tag,v in z['caps'][cap]['score'].items():
                        values['binary'+('32' if tag=='32' else '')]=v
                    if b=='live':
                        for study,panel in list(phases.items())[1:]:
                            row=panel[h,k]
                            check(row['paid']==z['paid'])
                            values.update({study+'/'+tag:v for tag,v in row['caps'][cap]['score'].items()})
                    units[h]=values
                root='/'.join((b,k,cap))
                tables[root]=tally(units.values(),lambda x:x)
                if b=='live':
                    for ref in ('live','conditional/conditional','posterior/learned'):
                        for rival in tables[root]:
                            if rival==ref or rival in ('reference','identity'):
                                continue
                            pairs[root+'/'+ref+' minus '+rival]=[
                                    (v[ref]-v[rival])/128 for v in units.values()]
    late=records('late')
    check([(r['group'],r['kind'],r['twin'],r['early']) for r in late]==
           [(h,k,i,j) for h in GROUPS for k in KINDS[:2] for i in (0,1) for j in (0,1)])
    tr=records('transport')
    check([(r['group'],r['kind'],r['adverse']) for r in tr]==
        [(h,k,a) for h in GROUPS for k in KINDS[:2] for a in (0,1)])
    for k in KINDS[:2]:
        for flag in (0,1):
            group=[r for r in late if r['kind']==k and r['early']==flag]
            for n in ('16','32'):
                root=f'late/{k}/{flag}/{n}'
                seq=[r['caps'][n]['score'] for r in group]
                tables[root]=tally(seq,lambda x:x)
                best='conditional' if n=='16' else 'conditional32'
                for rival in tables[root]:
                    if best!=rival and rival!='reference':
                        pairs[root+'/'+best+' minus '+rival]=np.array([
                            (v[best]-v[rival])/128 for v in seq]).reshape(8,2).mean(1)
            root=f'transport/{k}/{flag}'
            seq=[r['results']['score'] for r in tr if r['kind']==k and r['adverse']==flag]
            tables[root]=tally(seq,lambda x:x)
            for key in tables[root]:
                if key not in ('conditional_intact','reference'):
                    pairs[root+'/conditional minus '+key]=[(v['conditional_intact']-v[key])/128 for v in seq]
    profile=index('profile')
    curves={}
    caps=(2,3,4,6,10,16,18,32)
    for k in KINDS:
        for name in ('zero','hundred','thousand','conditional'):
            for choice in ('real','old','neutral'):
                by=[]
                for h in GROUPS:
                    unit=[z for z in profile[h,k]['rows'] if z['prior']==name and
                            (z['selection']==choice or z['n']==2)]
                    check(tuple(z['n'] for z in unit)==caps)
                    by.append([z['correct'] for z in unit])
                a=np.array(by)
                reached=[next((n for x,n in zip(row,caps) if x>=116),None) for row in a]
                curves[f'{k}/{name}/{choice}']=dict(counts=a.sum(0).tolist(),first_116=reached,
                     capped_units=sum(14*(i or 32) for i in reached),solved=sum(i is not None for i in reached))
    bills={}
    for name in ('study-live','study-blind','study-adaptive','study-special','addition','compress',
                 'posterior','late','transport','profile'):
        seq=records(name)
        bills[name]={j:round(sum(x[j] for x in seq),5) for j in
                 ('cpu','wall','child','charge') if j in seq[0]}
        bills[name]['sha']=digest(canonical(seq))
    return dict(counts=tables,curves=curves,bills=bills,comparisons=len(pairs),intervals=inference(pairs))


if __name__=='__main__':
    print(json.dumps(scorecard(),sort_keys=True,separators=(',',':')))
