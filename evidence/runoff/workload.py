"""Reconcile the revision work field with the transfer tested field from immutable units."""
from collections import Counter
from pathlib import Path
import json,sys
from lab.graph import check
from work.route import canonical,commit_once,digest
from prefill.select_data import read
from .endpoints import HOME,paths


def reconcile():
    reported = json.loads(HOME.with_name('endpoints.json').read_bytes())['outcomes']
    paid = read(HOME,paths)
    values = Counter()
    for i in range(128):
        item = paid[f'{i:03}.choose']
        _,k,arm = item['ix']
        result = item['data']
        check(digest(canonical(result))==item['sha'])
        if i<64:
            for name,e in dict(result['locks'],early=result['checkpoint']['early']).items():
                cost = 0 if name=='frozen' else e['work']
                check(cost==(0 if name=='frozen' else 2+32+32*301))
                values['revision/'+k+'/'+name] += cost
        else:
            for name,e in result['locks'].items():
                terms = 3 if name in ('intact','restored','wrong') else 4
                check(e['tested']==2+128*(1+25*terms*3))
                values[arm+'/'+k+'/'+name] += e['tested']
    check(set(values)==set(reported))
    affected = []
    for name,t in sorted(values.items()):
        if reported[name]['tested']!=t:
            check(name.startswith('revision/') and not reported[name]['tested'])
            affected.append(name)
    return dict(tested=values,corrected=affected,totals=sum(values.values()))


if __name__=='__main__':
    report = reconcile()
    print(report)
    if len(sys.argv)>1:
        commit_once(Path(sys.argv[1]),canonical(report)+b'\n')
