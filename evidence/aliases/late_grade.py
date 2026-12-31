"""Fit only the orientation after selecting each 16/24/32 decision."""
import gzip
import json
from . import host
from .acquire import ROOT,measure
from .judge import grade,over
from work.route import require,commit_once,canonical


def evaluate(row):
    g,k,t = row['g'],row['k'],row['tape']
    x,y = t['x'],t['y']
    words = host.goals(g)
    spec = host.source(g,k)
    target = [host.effects(spec,w)[1] for w in words]
    bad = over(row['cost']) or over(row['bill'])
    raw = {name:p['raw'] for name,p in row['runs'].items()}
    raw.update({a:row['restart'][a]['raw'] for a in ('fresh','projection')})
    raw.update(row['restart']['ordinary']['raw'])
    arms = {a:grade(v,x,y,words,target,bad) for a,v in raw.items()}
    arms['16'] = grade(raw['frozen'],x[:16],y[:16],words,target,bad)
    arms['neutral_own'] = grade(raw['neutral'],x[:16]+t['nx'],y[:16]+t['ny'],words,target,bad)
    arms['replay_own'] = grade(raw['replay'],x[:16]*2,y[:16]*2,words,target,bad)
    require(arms['revised']==arms['fresh']==arms['restore'],'restart')
    return arms


def main():
    archived = json.loads(gzip.decompress((ROOT/'reopen.json.gz').read_bytes()))
    out = []
    for p in archived:
        for row in p['rows']:
            arms,cost = measure(evaluate,row)
            out.append(dict(g=row['g'],k=row['k'],arms=arms,cost=cost))
    for k in host.KINDS[3:]:
        print(k,{a:sum(r['arms'][a]['hits'] for r in out if r['k']==k) for a in out[0]['arms']})
    print('differences by twin', [sum(a!=b for a,b in zip(p['rows'][0]['tape']['y'],
                                      p['rows'][1]['tape']['y'])) for p in archived])
    commit_once(ROOT/'late-grades.json.gz',gzip.compress(canonical(out),mtime=0))


if __name__=='__main__':
    main()
