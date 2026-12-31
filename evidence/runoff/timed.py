"""Read like-for-like timed link diagnostics without replacing the original receipt."""
import sys,json
from pathlib import Path
from work.route import canonical,digest,commit_once
from lab.graph import check

FIELDS = dict(links='correct_link',all_links='complete',exact='perfect',capacities='same_capacity')


def normalized():
    path = Path(__file__).with_name('buyer_results.json')
    raw = path.read_bytes()
    table = json.loads(raw)['totals']
    changes = []
    projected = {}
    for k,v in table.items():
        if k.startswith('coverage/') and 'correct_link' in v:
            projected[k] = {name:v[field] for name,field in FIELDS.items()}
            if v['links']!=projected[k]['links']:
                changes.append([k,v['links'],projected[k]['links']])
            check(v['links']>=projected[k]['links'])
    check(all('live_tuned/' not in k and 'live_first/' not in k for k,_,_ in changes))
    return dict(source=digest(raw),projection=projected,sha=digest(canonical(projected)),affected=changes)


if __name__=='__main__':
    r = normalized()
    print(len(r['projection']),len(r['affected']),r['sha'])
    if len(sys.argv)>1:
        commit_once(Path(sys.argv[1]),canonical(r)+b'\n')
