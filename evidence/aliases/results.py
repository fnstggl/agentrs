"""Read all per-group paired outcomes without accessing the trainer."""
from math import comb,log,sqrt
from .acquire import read,ROOT,BUYERS,ids
from .host import KINDS
from .judge import DEADLINES
from work.route import canonical,commit_once,require


def report():
    data = {}
    for b in BUYERS:
        chosen,scores = [read(s,b) for s in ('emitted','written')]
        require(all([(r['g'],r['k']) for r in group]==list(ids()) for group in (chosen,scores)),'pairs')
        aa = sorted(scores[0]['arms'])
        report = {}
        for k in KINDS:
            rows = [r for r in scores if r['k']==k]
            require(all(sorted(r['arms'])==aa for r in rows),'arms')
            results = {}
            for name in aa:
                values = [[r['arms'][name][h]['hits'] for h,_,_ in DEADLINES] for r in rows]
                first = [16 if a>=116 else 32 if u>=116 else 33 for a,u,_ in values]
                results[name] = dict(hits=values,sums=list(map(sum,zip(*values))),first=first,
                                     solved=[sum(i>=116 for i in x) for x in zip(*values)],
                                     capped=sum(min(32,v) for v in first))
            report[k] = results
        caps = [p for r in chosen for p in r['caps'].values()]
        costs = dict(writer_calls=sum(p['writer_calls'] for p in caps),
                     rules=sum(p['rules'] for p in caps),
                     encoded=sum(len(s) for p in caps for s in p['raw'].values()),
                     deployments=sum(len(r['arms'])*3 for r in scores))
        for label,rr in (('write',caps),('judge',scores)):
            costs[label] = dict(cpu=sum(p['cost']['cpu'] for p in rr),
                                wall=sum(p['cost']['wall'] for p in rr),
                                peak=max(p['cost']['kib'] for p in rr),
                                slowest=max(p['cost']['cpu'] for p in rr))
        data[b] = dict(report=report,cost=costs)
    arms = len(BUYERS)*(len(aa)+8)
    tests = len(KINDS)*(comb(arms,2)+comb(2*arms,2))
    return dict(data=data,arms=arms,contrasts=tests,radius=sqrt(2*log(40*tests)/8))


if __name__=='__main__':
    output = report()
    print(output['arms'],output['contrasts'],output['radius'])
    for b,row in output['data'].items():
        print(b,row['cost'])
    commit_once(ROOT/'results.json',canonical(output)+b'\n')
