"""Report actual matched service. Ignore the overwritten optimization counters."""
from .collect import read,ROOT,host,file
from .requests import POLICIES,DEADLINES
from changeover.result import timing
from work.route import digest,canonical,require,commit_once


def run():
    req,g = read('requests','star'),read('grade-requests','star')
    out = {}
    for a in POLICIES:
        stages = (32,) if a in ('one','single') else DEADLINES
        schedules = [t['schedules'][a] for t in req.values()]
        results = {k:[[t['grade'][a][str(n)]['credit'] for (_,j),t in g.items() if j==k]
                      for n in stages] for k in host.LAWS}
        for key,r in req.items():
            for n in map(str,stages):
                require(g[key]['grade'][a][n]['digest']==g[key]['grade']['fresh'][n]['digest'],
                        'forecast')
        calls = [c for t in schedules for c in t['records'].values()]
        out[a] = dict(**timing(t['cost'] for t in schedules),by_group=results,
            calls=len(calls),max_bytes=max(r['stored'] for r in calls),
            bytes=sum(t['stored'] for t in calls),
            total_grade=[sum(sum(v[i]) for v in results.values()) for i in range(len(stages))],
            forfeits=sum(not t['eligible'] for t in schedules),
            cpu_by_group=[sum(req[h,k]['schedules'][a]['cost']['cpu'] for k in host.LAWS)
                          for h in range(263100,263108)])
    return dict(report=out,grade=timing(t['cost'] for t in g.values()),
                inputs={name:digest(file(name,'star').read_bytes()) for name in
                        ('requests','grade-requests','tapes','star')},
                learned_retention='NOT_TESTED',counts='Use independent per-request replay')


if __name__=='__main__':
    data = run()
    commit_once(ROOT/'cache_results.json',canonical(data)+b'\n')
    for m,t in data['report'].items():
        print(m,t['cpu'],t['total_grade'],t['forfeits'],t['max_bytes'])
