"""Report the paired program checks. Try a post hoc compiler fallback."""
from collections import Counter
import json
from pathlib import Path
from lab.graph import check
from .paid import fixtures,MODES


def fallback(v):
    # Both runs use the same deterministic per-terminal tree on the
    # same purchased words through induction. Compilation uses no labels
    # until an artifact exists. Prefer predictive when it compiles.
    p=v['forward-scalar']
    if p.get('stop') in ('slots','registers','instructions'):
        return v['forward-scalar-flat']
    return p


def run(results):
    check(set(results)==set(dict(fixtures())))
    for v in results.values():
        check(set(v)==set(MODES)|{'capacity'})
        v['fallback']=fallback(v)
    for m in [*MODES,'fallback']:
        rows=[v[m] for v in results.values()]
        correct=[sum(v[m]['exact'] for n,v in results.items() if n.startswith(k))
                 for k in ['addressed','broadcast','reverse','generic']]
        stops=Counter(v['stop'] for v in rows if 'stop' in v)
        errors=sum(not v['exact'] and 'stop' not in v for v in rows)
        calls,moves=[sum(v['bill'][k] for v in rows) for k in ('responses','events')]
        print(m,*correct,sum(correct),errors,calls,moves,sorted(stops.items()))
    for m in ['vector','prefix','fixed32','forward-scalar','fallback']:
        common=[v for v in results.values() if v[m]['exact'] and v['sparse']['exact']]
        print('both',m,len(common),*[sum(v[arm]['bill'][k] for v in common)
              for arm in ['sparse',m] for k in ['responses','events']])
    print('all word errors')
    for n,v in results.items():
        for m in MODES:
            if v[m].get('first'):
                print(n,m,v[m]['first'])


if __name__=='__main__':
    run(json.loads(Path('splice/paid.json').read_bytes()))
