"""Replay only the blind branch, preserving every other raw output and charge."""
import gzip
import json
import sys
import numpy as np
from .acquire import CACHE, ROOT, BUYERS, read, measure, path
from .simple import blind, table
from .decide import graph
from .judge import evaluate
from work.route import require, canonical, digest, commit_once


def inspect(stage,buyer,rows):
    for row in rows:
        p = path(stage,buyer,row['g'],row['k'])
        commit_once(p,canonical(row))
    commit_once(ROOT/f'{stage}-{buyer}.json.gz',gzip.compress(canonical(rows),compresslevel=9,mtime=0))


def fix(buyer):
    # A former group is joined by a triggered copy then detached.
    w = [[0,1,3191],[1,1],[2,0,157],[1,2,4017],[1,0],[0]]
    require(table('Share',w)[1]==1,'detachment')
    inp = read('tapes',buyer)
    old = read('fits',buyer)
    changed = []
    saved = json.loads((ROOT/'partial.json').read_bytes())['completed'] if buyer=='pooled' else {}
    for t,r in zip(inp,old,strict=True):
        key = (r['g'],r['k'])
        if str(key) in saved:
            require(saved.pop(str(key))==digest(canonical(r)),'restart')
        require(key==(t['g'],t['k']),'units')
        for cap,o in r['caps'].items():
            n = int(cap)
            x,y = t['data']['x'][:n],t['data']['y'][:n]
            (m,b),cost = measure(blind,x,y)
            diff = [k for k in m if m[k]!=o['models'][k]]
            require(set(diff)<={'library','random'},'independent proposal changed')
            if diff or b!=o['work']['blind']:
                changed.append([*key,n,diff,o['work']['blind'],b])
            for name,p in m.items():
                raw = graph(p)
                o['models'][name] = p
                o['raw'][name] = raw
                o['programs'][name] = digest(raw.encode())
            o['work']['blind'] = b
            o['recheck'] = cost
            for field in ('cpu','wall'):
                o['cost'][field] += cost[field]
            o['cost']['kib'] = max(cost['kib'],o['cost']['kib'])
    require(not saved,'missing resume')
    print(buyer,len(changed),sum(bool(a[3]) for a in changed),flush=True)
    inspect('repaired',buyer,old)
    commit_once(ROOT/f'delta-{buyer}.json',canonical(changed)+b'\n')
    covered = 0
    rows = []
    for t,r in zip(inp,old,strict=True):
        g,k = t['g'],t['k']
        p = path('scores',buyer,g,k)
        if p.exists():
            row = json.loads(p.read_bytes())
            for a,v in r['caps'].items():
                for name,h in v['programs'].items():
                    require(row['arms'][name]['16' if a=='16' else 'cold']['hash']==h,'stale grade')
            covered += 1
        else:
            arms,cost = measure(evaluate,t,r)
            row = dict(g=g,k=k,buyer=buyer,arms=arms,cost=cost)
            commit_once(p,canonical(row))
        rows.append(row)
    print('unchanged completed cases',covered)
    inspect('scores',buyer,rows)


if __name__=='__main__':
    fix(sys.argv[1])
