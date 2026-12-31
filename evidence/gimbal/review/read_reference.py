"""Literal-reference parity and mathematical headroom on the Rival schedule."""
import argparse
import json
import math
from pathlib import Path
if __package__:
    from .read_world import HERE,KINDS,archive,require,sha,world
    from .read_alias import invisible,witness
else:
    from read_world import HERE,KINDS,archive,require,sha,world
    from read_alias import invisible,witness


def run(root):
    tapes,base,beam,grades=[archive(root,k+'-rival')for k in ('buy','grade-base','beam','grade-beam')]
    parity=('prefix','features','head','hits','strata','q','ok')
    rows=[]
    for t,b,f,h in zip(tapes,base,beam,grades,strict=True):
        k=t['k']
        s,a,c=world(t['g'],k)
        prior=b['extras']['oracle']
        require(s==prior['s'] and h['goals']==b['goals'])
        require(t['sha']==b['sha']==f['sha']==h['sha'])
        for n,m in ((16,16),(16,32),(32,32)):
            key='beam'+('-cold' if n==32 else '')
            arm=f['arms'][key]
            old=b['arms']['oracle'][str(m)]
            current=h['arms'][key][str(m)]
            require(old['ok'] and current['ok'])
            require(old['artifact']==prior['sha'] and current['artifact']==arm['sha'])
            require(all(current[name]==old[name] for name in parity))
            require(not witness(s,arm['s'],True))
            delta=[]
            if s!=arm['s']:
                require(s[:2]==arm['s'][:2] and s[3]==arm['s'][3])
                delta=[j+1 for j,(x,y)in enumerate(zip(s[2],arm['s'][2]))if x!=y]
                require(len(delta)>0 and set(delta)<=set(invisible(s)[0]))
            rows.append([t['g'],k,n,m,current['q'],delta,old['artifact'],current['artifact']])
    summary={}
    for kinds,title in [(KINDS[:3],'control'),(KINDS[3:],'changed'),(('Frame',),'Frame'),(('Clutch',),'Clutch')]:
        for n,m in [(16,16),(16,32),(32,32)]:
            cells=[r for r in rows if (r[2],r[3])==(n,m) and r[1]in kinds]
            require(len(cells)==8*len(kinds))
            q=[c[4] for c in cells]
            mean=math.fsum(q)/len(q)
            summary[f'{title} {n} {m}']=dict(count=len(q),mean=mean,minimum=min(q),
              room=1-mean,under=sum(v<1-.03125 for v in q),aliases=sum(bool(r[5])for r in cells))
    return dict(count=len(rows),sha=sha(rows),summary=summary)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    print(json.dumps(run(p.parse_args().root),indent=2,sort_keys=True))
