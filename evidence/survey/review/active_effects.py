"""Paired acquisition comparisons across the eleven registered development schedules."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse
import math
if __package__:
    from . import read_investigate as b,read_survey as u,survey_math as a
else:
    import read_investigate as b,read_survey as u,survey_math as a


ROOTS=tuple(u.BUYERS)+b.BUYERS
STAGES=('plain','rival','phase','learn','relation','project')
POSTERIOR=('rival','phase','marginal','projected')


def tally(root,schedule):
    records=defaultdict(list)
    ident=[v['sha'] for v in u.archive(root,'tapes-'+schedule)]
    for stage in STAGES:
        rows=u.archive(root,f'grade-{stage}-{schedule}')
        a.check(ident==[v['sha'] for v in rows],'grade tapes')
        for record in rows:
            for m,scores in record['arms'].items():
                a.check(set(scores)==({'32'} if m.endswith('-cold') else {'16','32'}),'deadlines')
                if '16' in scores:
                    a.check(all(scores['16'][k]==scores['32'][k] for k in ('hits','prediction','artifact','head')),
                            'frozen equality')
                for cap,row in scores.items():
                    a.check(row['iid']+row['persistence']==row['hits']==row['q']*3072,'counts')
                    records[record['k'],cap,m].append(row)
    totals={}
    for (k,n,m),rows in records.items():
        a.check(len(rows)==8,'groups')
        sums={q:sum(r[q] for r in rows) for q in
              ('hits','whole','law','inverse','ok','paid_wrong','head_floor','iid','persistence')}
        sums.update(group_hits=[r['hits'] for r in rows],wrong=[r['wrong'] for r in rows],
                    service=sum(100*r['hits']>=95*3072 for r in rows))
        totals[schedule,k,n,m]=sums
    return totals


def effect(x,y):
    gaps=[i-j for i,j in zip(x,y,strict=True)]
    return dict(differences=gaps,total=sum(gaps),positive=sum(k>0 for k in gaps),
                negative=sum(k<0 for k in gaps))


def selections(totals):
    result={}
    for law in ('Lag','Run'):
        for prefix,tag in [('16',''),('32','-cold')]:
            def read(schedule,method):
                return totals[schedule,law,prefix,method+tag]['group_hits']
            main=read('delayed','direct')
            row={}
            for schedule in ROOTS:
                here=read(schedule,'direct')
                nums={m:sum(read(schedule,m)) for m in POSTERIOR}
                peak=max(nums.values())
                ties=[m for m in POSTERIOR if nums[m]==peak]
                row[schedule]=dict(direct=sum(here),group_hits=here,delayed_minus=effect(main,here),posterior=nums,
                       posterior_vs_delayed={m:effect(read(schedule,m),main) for m in POSTERIOR},
                       direct_vs_best={m:effect(here,read(schedule,m)) for m in ties})
            result[law+'/'+prefix]=row
    return result


def run(root):
    totals={}
    for schedule in ROOTS:
        totals.update(tally(root,schedule))
    cells=Counter((b,k,n) for b,k,n,m in totals)
    a.check(len(cells)==110 and all(v==(31 if n=='16' else 60) for (b,k,n),v in cells.items()),'coverage')
    summary={'/'.join(k):v for k,v in totals.items()}
    return dict(records=len(summary)*8,within_schedule=sum(math.comb(v,2) for v in cells.values()),
                cross_same_arm=math.comb(len(ROOTS),2)*91*5,total_hash=a.sha(summary),
                comparisons=selections(totals))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args()
    print(a.canonical(run(args.root)).decode())
