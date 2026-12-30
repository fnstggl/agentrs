"""Aggregate archived trial records. Counts are per source and schedule."""
from .archive import data,BUYERS,KINDS,canonical,check


def run():
    rec=data()
    main={}
    totals={}
    for engine in ('sat','factor'):
        for b in BUYERS:
            stem=b+'-'+engine
            section={}
            details=[]
            seconds=0
            acquisitions=0
            for k in KINDS:
                both=[]
                for g in range(8):
                    name=f'{g}-{k}-{stem}.json'
                    v,elapsed=rec['scores/'+name]
                    body,charge=rec['pilot/'+name]
                    check(body['rows']==rec[f'pilot/{g}-{k}-{b}-sat.json'][0]['rows'])
                    both.append(v)
                    seconds+=elapsed
                    details.append(charge)
                    acquisitions+=body['fresh']
                section[k]={}
                for t,u in [('16','16'),('16','32'),('32','32')]:
                    row={}
                    support=[v[t]['stats']['cost'] for v in both]
                    row.update(complete=sum(z['complete'] for z in support),
                               unique=sum(z['complete'] and z['models']==1 for z in support),
                               included=sum(v[t]['inclusion'] for v in both))
                    for a in both[0][t]['arms']:
                        values=[v[t]['pool'][v[t]['arms'][a]][u] for v in both]
                        row[a]=[sum(item[key] for item in values) for key in ('hits','whole','exact')]
                    section[k][t+'-'+u]=row
            totals[stem]=dict(fresh=acquisitions,cpu=round(sum(x['cpu'] for x in details),4),
                              wall=round(sum(x['wall'] for x in details),4),
                              peak_kib=max(x['peak_kib'] for x in details),
                              judge=round(seconds,4))
            main[stem]=section
    trim={}
    for k in KINDS[2:]:
        cases=[rec[f'deletion/{g}-{k}.json'][0] for g in range(8)]
        trim[k]=[dict(first=v['first'],greedy=[len(set(z['keep'])) for z in v['orders']]) for v in cases]
    return dict(totals=totals,performance=main,hindsight=trim)


if __name__=='__main__':
    print(canonical(run()).decode())
