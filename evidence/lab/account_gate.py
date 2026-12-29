"""Costs in the existing development logs. One charge for the shared practice.
Unit costs reflect console interactions only, without claims about FLOPs.
"""
from pathlib import Path
import sys,json
from collections import Counter


def summarize(paths):
    def records(path):
        return list(map(json.loads,Path(path).read_text().splitlines()))
    panels=list(map(records,paths))
    assert len(panels)==2 and [len(d) for d in panels]==[8,8]
    for h,u in zip(*panels):
        for k in ('seed','trees','shuffled','practice'):
            assert h[k]==u[k]
    def totals(rows):
        rows=list(rows)
        return {k:(max if k=='peak_kib' else sum)(r[k] for r in rows) for k in rows[0]}
    pilot=records(Path(__file__).parents[1]/'pilot.jsonl')
    result=dict(recurrent=totals(h['train'] for h in pilot if not h['shuffled']),
                shuffled_recurrent=totals(h['train'] for h in pilot if h['shuffled']),
                shared_practice=totals(h['practice'] for h in panels[0]),
                evaluation=totals(h['evaluation'] for p in panels for h in p))
    result['features']=[dict(seed=h['seed'],policy=h['trees']) for h in panels[0]]
    summaries=[]
    for p in panels:
        for k in ('copies','duplicate'):
            items=[r[k] for h in p for r in h['rows']]
            best=max(('fixed','fitted','spread','nearest','correlation','exact','double'),
                     key=lambda n:sum(1000*z[n]['quality']-z[n]['fee'] for z in items))
            d=dict(origin=p[0]['origin'],variant=k,blind=best)
            for name in ('live',best,'priority','shuffled','adaptive'):
                records2=[z[name] for z in items]
                d[name]=dict(paid_moves=sum(len(z['seq'].rstrip('8')) for z in records2),
                             readings=sum(z['seq'].count('6') for z in records2),
                             fees=sum(z['fee'] for z in records2),
                             successes=int(sum(z['quality'] for z in records2)),
                             count=len(records2))
            summaries.append(d)
    result['arms']=summaries
    return result


if __name__=='__main__':
    print(json.dumps(summarize(sys.argv[1:]),indent=2))
