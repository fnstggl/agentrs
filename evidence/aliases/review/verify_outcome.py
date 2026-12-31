"""Check follow-up aggregation against both independent replay receipts."""
from math import sqrt,log
from pathlib import Path
import json
import sys

if __package__:
    from . import verify_preferences as v
else:
    import verify_preferences as v


def review(folder):
    report=json.loads((folder/'outcome.json').read_bytes())
    here=Path(__file__).resolve().parent
    full=json.loads((here/'verify_preferences.json').read_bytes())
    late=json.loads((here/'verify_late.json').read_bytes())
    check=v.check
    aliases=dict(tapes='acquire',fits='search',scores='ordinary',emitted='emit',written='neural')
    check(set(full)==set(report['data'])==set(v.BUYERS),'buyer set')
    for b,receipt in full.items():
        source=report['data'][b]
        cost=source['cost']
        check(cost['settings']==receipt['prices'] and cost['init']==receipt['initialization'][0]
              and cost['lines']==receipt['conventional']['program_lines'],'work')
        for stage,name in aliases.items():
            items=cost[name]
            elapsed=receipt['clock'][stage]
            for key in ('cpu','wall','peak','slowest'):
                check(abs(items[key]-elapsed[key])<=.00000051,'time or RSS')
        score=source['report']
        series={}
        for k,arms in score.items():
            check(set(arms)==set(v.NAMES),'arm set')
            series[k]=[{name:row['hits'][i] for name,row in arms.items()} for i in range(8)]
        check(v.r.sha(series)==receipt['series'],'group vectors')
        counted=v.summarize(series)
        check(v.r.sha(counted)==receipt['summary'],'thresholds')
        for law in counted:
            for name,(totals,solved,first) in counted[law].items():
                item=score[law][name]
                check([item[k] for k in ('sums','solved','first','capped')]==
                      [totals,solved,first,256-16*first.count(16)],'censoring')
    late_out=report['late']
    check(late_out['total']==late['hits'],'late totals')
    for key,tag in dict(branch='late_arms',cold='cold',grade='judge',tape='buy').items():
        check(abs(late['costs'][key]['cpu']-late_out['costs'][tag])<=.00000051,'late cost')
    n=(len(full)+len(v.p.BUYERS))*len(v.NAMES)
    contrasts=5*sum(q*(q-1)//2 for q in [n,n*2])
    m=len(late['hits']['Share'])
    extra=m*(m-1)
    for q,t,z in [(contrasts,report,'m'),(extra,late_out,'contrasts')]:
        check(t[z]==q and t['radius']==sqrt(log(40*q)/4),'paired width')
    return dict(inquiry=contrasts,late=extra,report=v.r.sha(report))


if __name__=='__main__':
    print(v.r.canonical(review(Path(sys.argv[1]) if len(sys.argv)>1 else Path('aliases'))).decode())
