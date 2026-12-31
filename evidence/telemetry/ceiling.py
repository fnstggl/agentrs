"""Disagreement certificate for the full assignment family on these exact goals."""
from .host import events, world
from .interface import PAIRS
from .records import read, require, measure, canonical, commit_once, ROOT
import numpy as np


def exposure(x,target,posted):
    old = 0
    diff = []
    for value,hit in zip(x.T,target.T,strict=True):
        diff.append(value^old)
        old = np.where(hit,value,old) if posted else value
    masks = np.asarray(PAIRS)
    on = (np.stack(diff,axis=1)[:,:,None]&masks)==masks
    contradictions = (on&~target[:,:,None]).any(1).sum(0)
    return on,contradictions


def different(on,contradictions,target):
    # If an alternative has <d bad words, every one of its pairs has <d
    # quiet-word conflicts. Their union must hit all events on all good words.
    for d in range(len(on),0,-1):
        maybe = contradictions<d
        uncovered = target&~on[:,:,maybe].any(2)
        if not maybe.any() or int(uncovered.any(1).sum())>=d:
            return d
    return 0


def lower(x,z,posted,edges):
    on,neg = exposure(x,z,posted)
    present = np.isin(PAIRS,edges)
    extra = int(neg[~present].min())
    include = on[:,:,present]
    sole = include&(include.sum(2)==1)[:,:,None]
    missing = int(sole.any(1).sum(0).min())
    opposite = different(*exposure(x,z,not posted),z)
    flipped = [different(*exposure(x,~z,u),~z) for u in (False,True)]
    least = min(extra,missing,opposite,*flipped,int(z.sum()),int((~z).sum()))
    return dict(extra=extra,missing=missing,opposite=opposite,flipped=flipped,least=least)


def check_all():
    fits,grades,goals = (read(k) for k in ('refine-rival','checked-rival','goals'))
    out = []
    for key,item in fits.items():
        g,k = key
        post,edges,f,m,sign = world(g,k)
        trial = item['arms']['stable-cold']
        require((trial['posted'],trial['edges'])==(post,edges),'not recovered')
        row = grades[key]['arms']['stable-cold']['32']
        require(row['ok'],'work')
        if k not in ('Adjacent','Posted'):
            continue
        x = np.asarray(goals[key]['x'])
        z = np.array([events(post,edges,w) for w in goals[key]['x']],bool)
        info = lower(x,z,post,edges)
        loss = info['least']/2*((100-f-m)/100)**2/x.size
        out.append(dict(g=g,k=k,**info,rival=row['q'],other_upper=1-loss,
                        strict=bool(row['q']>1-loss)))
    return out


if __name__=='__main__':
    rows,cost = measure(check_all)
    print(sum(r['strict'] for r in rows),min(r['least'] for r in rows),
          min(r['rival']-r['other_upper'] for r in rows))
    commit_once(ROOT/'ceiling.json',canonical(dict(rows=rows,cost=cost))+b'\n')
