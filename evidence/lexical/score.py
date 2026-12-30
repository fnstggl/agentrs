"""All failures in the denominator. Do not pool anonymizations for inference."""
from audit import HERE,json,require
from archive import unpack
import sys


def report(bundle,arms):
    grades=list(map(json.loads,bundle['grades.jsonl'].splitlines()))
    print('scheduled',len(grades),'deployed',sum(r[7]!=None for r in grades))
    for name in ('csv','shell','keep','relabel'):
        a=[r for r in grades if r[0]==name]
        print(name)
        for n in (16,32):
            for arm in dict.fromkeys(r[3] for r in a if r[2]==n):
                cell=[r for r in a if r[2:4]==[n,arm]]
                require(len(cell)==4 or arm in ('target','parent'))
                print(n,arm,sum(r[5] for r in cell),sum(r[6] for r in cell),sum(r[7]!=None for r in cell),
                      sum(r[8] for r in cell))
        for m in arms:
            records=[json.loads(bundle[f'{name}{b}{m}.json']) for b in range(4)]
            events=[e for r in records for e in r['log'] if e.get('at') is not None]
            refuted=[e for e in events if e['y'][e['at']]!=e['predictions'][0][e['at']]]
            hits=sum(e['y']==e['predictions'][1] for e in events)
            cost=sum(sum(r['cpu16'].values())+sum(r['cpuExtra'].values()) for r in records)
            print(m,'offers/refuted/rival exact',len(events),len(refuted),hits,'CPU us',cost)


if __name__=='__main__':
    from panel import MODES
    report(unpack([HERE/'receipts0.txt']),MODES)
