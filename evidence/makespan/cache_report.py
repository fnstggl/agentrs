"""Matched schedules, with all preparation inside the recorded decision path."""
from .collect import read,ROOT,file,host
from .serve import ARMS,TIMES
from changeover.result import timing
from work.route import canonical,digest,commit_once,require


def report():
    raw,grade = read('service','challenge'),read('grade-service','challenge')
    records = {}
    for a in ARMS:
        calls = [r['services'][a] for r in raw.values()]
        times = [32] if a in ('single','one') else TIMES
        entries = [r for u in calls for r in u['decisions'].values()]
        quality = {k:[[row['results'][a][str(n)]['credit'] for (g,j),row in grade.items() if j==k]
                   for n in times] for k in host.LAWS}
        cpu = [sum(raw[g,k]['services'][a]['cost']['cpu'] for k in host.LAWS)
               for g in range(481600,481608)]
        for r in grade.values():
            for n in map(str,times):
                require(r['results'][a][n]['sha']==r['results']['reset'][n]['sha'],'price parity')
        records[a] = dict(**timing(t['cost'] for t in calls),cpu_by_group=cpu,
                          calls=len(entries),hits={k:list(map(sum,q)) for k,q in quality.items()},
                          by_group=quality,max_storage=max(t['stored'] for t in entries),
                          peak_tables=max(t['retained'] for t in entries),
                          bytes_emitted=sum(t['bytes'] for t in entries),
                          counters={name:sum(t['counts'].get(name,0) for t in entries)
                                    for name in ('profile_predictions','materialized_arcs','filter_predictions',
                                                 'synthetic_predictions','constraint_calls')},
                          forfeits=sum(not t['eligible'] for t in calls))
    reduction = {}
    for a,b in [('live','reset'),('single','one')]:
        reduction[a] = dict(reference=b,saving=1-records[a]['cpu']/records[b]['cpu'],
                  by_group=[1-q/v for q,v in zip(records[a]['cpu_by_group'],records[b]['cpu_by_group'])])
    return dict(learned_retention='NOT_TESTED',service=records,reduction=reduction,
                judge=timing(t['cost'] for t in grade.values()),
                archives={s:digest(file(s,'challenge').read_bytes()) for s in
                          ('tapes','challenge','service','grade-service')})


if __name__=='__main__':
    out = report()
    commit_once(ROOT/'cache_results.json',canonical(out)+b'\n')
    print(out['reduction'])
    for a,t in out['service'].items():
        print(a,t['cpu'],t['max_storage'],t['counters'],t['forfeits'])
