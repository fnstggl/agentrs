"""Reconstruct the common thermal populations and their independent reach receipts."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import numpy as np
if __package__:
    from .read_trajectory import decision,reach
    from .read_world import HERE,archive,binary,goals,require,sha,signal,world
else:
    from read_trajectory import decision,reach
    from read_world import HERE,archive,binary,goals,require,sha,signal,world

BUYERS=('plain','cover','local','active','rival')


def rebuild(root):
    records=[]
    bill=Counter()
    for b in BUYERS:
        tapes,releases,oracle=[archive(root,k+'-'+b)for k in ('buy','base','reach')]
        for tape,release,ceiling in zip(tapes,releases,oracle,strict=True):
            require(tape['sha']==release['sha']==ceiling['sha'])
            s,r=world(tape['g'],tape['k'])
            u=np.vstack(goals(tape['g']))
            actual=signal(s,u)[0]^r
            for n,name in [(16,'consensus'),(32,'consensus-cold')]:
                x,y=tape['x'][:n],tape['y'][:n]
                arm=release['arms'][name]
                w=arm['work']
                a,pol,i,loss=decision(x,y,arm,False)
                row=reach(a,pol,i,loss,actual,u,w['candidates'],w['ticks'])
                require(ceiling['checks'][name]==row,'population reach')
                require(arm['prefix']==sha([x,y]))
                bill['fits']+=1
                bill['stops']+=int(w['stop'])
                bill['trials']+=w['cases']
                bill['members']+=len(a)
                bill['accepted']+=w['accepted']
                bill['held_ticks']+=row['all_ticks']
                records.append([b,tape['g'],tape['k'],n,arm['prefix'],a.tolist()])
    require(len(records)==400)
    return records,dict(stats=bill,sha=sha(records))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',default=HERE,type=Path)
    p.add_argument('cache',type=Path)
    opt=p.parse_args()
    rows,receipt=rebuild(opt.root)
    opt.cache.write_bytes(gzip.compress(binary(rows),mtime=0))
    print(json.dumps(receipt,sort_keys=True,indent=2))
