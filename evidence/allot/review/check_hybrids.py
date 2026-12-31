"""Evaluator-only reconstruction of the request, slot and allocation replacements."""
from pathlib import Path
from itertools import product
from fractions import Fraction
import json
import sys
if __package__:
    from . import check_locked as d
else:
    import check_locked as d

v=d.v
check=v.check


def grade(z,y,actual,target):
    a,b=v.refit(z[:len(y)],y)
    # All scales are at least two, so with the true display a hit
    # under radius .9 is equivalent to an exact count.
    exact=sum(i==j for i,j in zip(z[32:],actual[32:]))
    paid=sum(i==j for i,j in zip(z[:len(y)],actual))
    hits=sum(abs(a+b*t-Fraction(u))<=Fraction(9,10) for t,u in zip(z[32:],target,strict=True))
    return [hits,exact,paid],float(a),float(b)


def verify(folder,solver,buyer,arm):
    record=json.loads((folder/f'swaps-{buyer}-{arm}.json').read_bytes())
    releases=[v.archive(folder,z,buyer) for z in ('tapes',solver,'grade-'+solver)]
    rows=record['cases']
    check([(q['g'],q['k']) for q in rows]==list(product(v.GROUPS,v.LAWS[3:])),'cells')
    index={(q['g'],q['k']):q for q in rows}
    acc={law:{cap:{} for cap in d.STAGES} for law in v.LAWS[3:]}
    worst=0.
    total=0
    for t,f,shown in zip(*releases,strict=True):
        g,k=t['g'],t['k']
        if k not in acc:
            continue
        q=index[g,k]
        v.allowed(q['cost'],float('inf'))
        x,y=v.evidence(t,buyer)
        s=v.site(g,k)
        words=x+v.goals(g)
        actual=v.count(k,s['v'],words)
        target=v.clean(s,actual[32:])
        check(set(q['results'])==set(d.STAGES),'caps')
        for stage,(lock,cap) in d.STAGES.items():
            m=f['caps'][lock]['models'][arm]
            check(len(q['results'][stage])==8,'replacements')
            for left,right,law in product(range(2),repeat=3):
                sig=f'{left}{right}{law}'
                expected=q['results'][stage][sig]
                w=[s['v'][i] if a else m['v'][i] for i,a in enumerate([left,right])]
                z=v.count(k if law else m['kind'],w,words)
                triple,a,b=grade(z,y[:cap],actual,target)
                worst=max(worst,abs(a-expected['intercept']),abs(b-expected['slope']))
                check([expected[j] for j in ('hits','perfect_head','evidence')]==triple,'counterfactual')
                if sig=='000':
                    check(triple[0]==shown['caps'][stage][arm]['hits'],'unchanged endpoint')
                if sig=='111':
                    check(triple[1:]==[128,cap],'true projection')
                bucket=acc[k][stage].setdefault(sig,[0,0,0])
                for i,value in enumerate(triple):
                    bucket[i]+=value
                total+=1
    check(worst<1e-10 and acc==record['table'],'summary')
    summary={k:{a:[z['000'][0],z['000'][1],z['100'][0],z['010'][0],z['001'][0],z['111'][0]]
                for a,z in block.items()} for k,block in acc.items()}
    splits={}
    for k,tallies in acc.items():
        early=tallies['16']['000'][2]
        late=tallies['frozen']['000'][2]-early
        slopes=[[abs(r['results'][cap]['000']['slope']) for r in rows if r['k']==k]
                for cap in d.STAGES]
        splits[k]=dict(early=early,later=late,cold=tallies['cold']['000'][2],
                       mean_scale=[round(sum(u)/8,8) for u in slopes])
    return dict(sha=v.sha(record),checks=total,max_difference=worst,summary=summary,
                agreement=splits,clock=v.clocks([q['cost'] for q in rows]))


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('allot')
    pairs=sys.argv[2:] or ['search-blind-protected','search-blocks-protected','search-challenge-protected',
                                'paired-blocks-paired','challenge-challenge-challenge']
    print(v.canonical({p:verify(folder,*p.split('-')) for p in pairs}).decode())
