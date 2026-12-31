"""Reconstruct the delayed installation buyer, including posterior forecasts."""
from collections import Counter
from pathlib import Path
import argparse
import json
if __package__:
    from .read_motion import archive,require,sha,verify,eligible
    from .read_factor import action,mass_close
else:
    from read_motion import archive,require,sha,verify,eligible
    from read_factor import action,mass_close


def delayed(t):
    require(t['installation']==t['g']+2000)
    verify(t|{'g':t['installation']},'rival')
    require(t['ok'] and eligible(t['replay']))


def audit(root):
    cache={}
    work=Counter()
    seals=[]
    for t in archive(root,'buy-late'):
        delayed(t)
        x,y=t['x'],t['y']
        cloud=Counter(moves=256,orders=32)
        require(len(t['events'])==32)
        delta=(y[0]-2)%7
        for i,e in enumerate(t['events']):
            require((e['before'],e['n'],e['opening'])==(t['seals'][i],i,i<2))
            if i<2:
                continue
            key=sha([x[:i],[(v-delta)%7 for v in y[:i]]])
            if key not in cache:
                cache[key]=action(x[:i],y[:i])
            w,bins,mass,bill=cache[key]
            require((w,delta,bins,bill)==(x[i],e['offset'],e['forecast'],e['work']))
            mass_close(e['masses'],mass)
            cloud.update(bill)
            seals.append([t['installation'],t['k'],key,w,bins,mass])
        require(t['work']==dict(cloud))
        work.update(cloud)
    return dict(actions=len(seals),distinct=len(cache),work=dict(work),digest=sha(seals))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    print(json.dumps(audit(p.parse_args().root),sort_keys=True,indent=2))
