"""Postselection ablations of each deployed learned action on the same jobs."""
from collections import defaultdict
import argparse
from pathlib import Path
import json
import math
import numpy as np
if __package__:
    from .read_pairs import BUYERS,construction,decode
    from .read_world import HERE,archive,goals,ols,quality,require,sha,signal,world
else:
    from read_pairs import BUYERS,construction,decode
    from read_world import HERE,archive,goals,ols,quality,require,sha,signal,world


def jobs(s,field):
    return np.concatenate([signal(s,w)[0].ravel()for w in field])


def arm(t,n,s,field):
    xx=t['x'][:n]
    yy=t['y'][:n]
    slope,bias=ols(signal(s,xx)[0],yy)
    return jobs(s,field)*slope+bias


def effects(root):
    out=defaultdict(list)
    frame=[]
    for b in BUYERS:
        sets=[archive(root,k+'-'+b)for k in
              ('buy','base','edit','grade-base','grade-edit')]
        for t,r,d,rb,rd in zip(*sets,strict=True):
            if t['k'] not in ('Fade','Trail'):
                continue
            g=t['g']
            s,a,c=world(g,t['k'])
            field=goals(g)
            target=jobs(s,field)*a+c
            for name,tag,n in [('early','',16),('frozen','',32),('fresh','-cold',32)]:
                ancestor='reheat-minimum'+tag
                v=r['arms'][ancestor]['s']
                chosen=d['arms']['learned'+tag]
                j=chosen['work']['index']
                if j:
                    moves,block=construction(v)
                    count=len(moves)
                    require(moves[j-1].tolist()==chosen['work']['action'])
                    models=[v,decode(block[j]),decode(block[j+count]),chosen['s']]
                    require(decode(block[j+2*count])==chosen['s'])
                else:
                    models=[v]*4
                q=[quality(arm(t,n,m,field),target)[2] for m in models]
                old,first,second,joint=q
                for z,value in ((rb['arms'][ancestor][str(n)],old),
                                (rd['arms']['learned'+tag][str(n)],joint)):
                    require(z['ok'] and abs(z['q']-value)<2.e-11)
                delta=joint-old
                row=dict(anchor=old,swap=first,temporal=second,both=joint,
                         delta=delta,changed=bool(j),gain=delta>1.e-10,
                         loss=delta< -1.e-10,harm=delta< -.02,
                         better_than_components=joint>max(first,second)+1.e-10,
                         component_loss=joint<min(first,second)-1.e-10,
                         synergy=joint-first-second+old,
                         joint_only_gain=joint>old+1.e-10 and old+1.e-10>=max(first,second),
                         already_true=bool(v==s),became_true=bool(chosen['s']==s and v!=s))
                out[name].append(row)
                out[f"{name} {t['k']}"].append(row)
                out[f'{name} {b}'].append(row)
                frame.append([g,t['k'],b,name,j,[round(y,12)for y in q]])
    def reduce(rows):
        return dict(n=len(rows),**{k:sum(int(r[k]) for r in rows) if type(rows[0][k]) is bool else
                        round(math.fsum(r[k]for r in rows)/len(rows),10)for k in rows[0]})
    return dict(digest=sha(frame),groups={k:reduce(v)for k,v in out.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    print(json.dumps(effects(p.parse_args().root),sort_keys=True,separators=(',',':')))
