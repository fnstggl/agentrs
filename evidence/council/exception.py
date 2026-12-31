"""A paid practice device using a single hierarchy with local exceptions."""
import json
from random import Random
from .practice import schedule
from .interface import history,prices
from .records import CACHE,ROOT,pack,measure,require,digest,canonical,commit_once


def episode(h,i):
    seed = 5100000+10000*h+i
    r = Random(seed)
    rank = [0]+r.sample(range(1,13),12)
    appeal = bool(r.getrandbits(1))
    f,m,sign = r.choice((3,8,15)),r.choice((3,8,15)),r.getrandbits(1)
    exceptions = Random(seed+800000)
    u = exceptions.choice((0,.08,.16,.24))
    beats = [[rank[a]>rank[b] for b in range(13)] for a in range(13)]
    for a in range(1,13):
        for b in range(a+1,13):
            if exceptions.random()<u:
                beats[a][b],beats[b][a] = beats[b][a],beats[a][b]
    noise = Random(seed+400000)
    x = schedule(seed+200000)
    y = []
    for w in x:
        out = []
        leader = prev = w[0]
        for c in w[1:]:
            accept = c!=leader and (beats[c][leader] or (appeal and beats[c][prev]))
            p = 100-m if accept else f
            out.append(int(noise.random()<(100-p if sign else p)/100))
            if accept:
                leader = c
            prev = c
        y.append(out)
    history(x,y,32)
    return [x,y]


def rows(h):
    folder = CACHE/'exceptions'/str(h)
    folder.mkdir(exist_ok=True,parents=True)
    for i in range(1064):
        p = folder/f'{i}.json'
        if not p.exists():
            rec,cost = measure(episode,h,i)
            commit_once(p,canonical(dict(h=h,i=i,paid=rec,cost=cost)))
        item = json.loads(p.read_bytes())
        require((item['h'],item['i'])==(h,i),'practice identity')
        yield item


def main():
    blocks = []
    for h in range(8):
        items = list(rows(h))
        for part,a in [('train',items[:1000]),('validate',items[1000:])]:
            data = [t['paid'] for t in a]
            blocks.append(dict(h=h,part=part,prices=prices(32*len(a)),
                               sha=digest(canonical(data)),units=[digest(canonical(t)) for t in data],
                               cpu=sum(t['cost']['cpu'] for t in a),
                               wall=sum(t['cost']['wall'] for t in a),
                               kib=max(t['cost']['kib'] for t in a)))
        print(h,'exceptions',flush=True)
    commit_once(ROOT/'exceptions.json.gz',pack(blocks))


if __name__=='__main__':
    main()
