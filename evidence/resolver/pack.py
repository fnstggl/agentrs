"""Compact purchase evidence. Deterministic reconstruction never calls the host."""
import gzip
import json
import sys
from .collect import ROOT,file,read
from .acquire import NAMES,purchase
from .predict import priors
from work.route import digest,canonical,require,commit_once


def pack_event(e):
    if not e['n']:
        return e
    out = {k:v for k,v in e.items() if k not in ('forecast','gain')}
    out['sha'] = digest(canonical(e))
    for k in ('forecast','gain'):
        out[k] = [row[e['index']] for row in e[k]]
        out[k+'_top'] = [[row[j] for j in pair] for row,pair in zip(e[k],e['choice'])]
    return out


def reduced(data):
    return dict(**{k:v for k,v in data.items() if k!='events'},sha=digest(canonical(data)),
                events=list(map(pack_event,data['events'])))


def pack(tag):
    rows=read('tapes',tag)
    for row in rows.values():
        row['data']=reduced(row['data'])
    out=dict(source=digest(file('tapes',tag).read_bytes()),cases=list(rows.values()))
    commit_once(file('compact',tag),gzip.compress(canonical(out),mtime=0))


def restore(row,weights,tag):
    d=row['data']
    def recorded(q):
        nonlocal i
        require(q==d['x'][i],'different purchase')
        i+=1
        return d['y'][i-1]
    i=0
    p=priors(weights,(row['g']-593400)%4)
    raw=purchase(recorded,p,tag)
    require(i==32 and canonical(reduced(raw))==canonical(d),'commitment')
    return dict(row,data=raw)


def expand(tag,count=40):
    out=json.loads(gzip.decompress(file('compact',tag).read_bytes()))
    weights=json.loads((ROOT/'learning.json').read_bytes())
    rows=[restore(r,weights,tag) for r in out['cases'][:count]]
    if count<40:
        return
    data=gzip.compress(canonical(rows),compresslevel=9,mtime=0)
    require(len(rows)==40 and digest(data)==out['source'],'source')
    commit_once(file('tapes',tag),data)


if __name__=='__main__':
    for name in sys.argv[2:] or NAMES:
        require(name in NAMES,'buyer')
        {'pack':pack,'expand':expand}[sys.argv[1]](name)
        print(name,flush=True)
