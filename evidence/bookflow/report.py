"""Headroom for any possible learner against the public inverse, in goal units."""
import base64
import json
import lzma
from collections import Counter
from pathlib import Path
import numpy as np
from lab.graph import check
from work.route import digest,canonical
from rheology.report import inference

ROOT=Path(__file__).parent
GROUPS=range(8)
KINDS=('status','balance','keep','invert','wire')
BUYERS=('passive','fixed','feedback')


def read(h):
    p=ROOT/f'pilot-{h}.xz.b64'
    data=lzma.decompress(base64.b64decode(p.read_bytes().strip(),validate=True))
    rows=list(map(json.loads,data.splitlines()))
    check([(x['group'],x['kind'],x['side']) for x in rows]==[
           (h,k,i) for k in KINDS for i in range(2 if k in KINDS[:2] else 1)])
    return rows


def aggregate():
    rows=[r for h in GROUPS for r in read(h)]
    check(all(set(r['paths'])==set(BUYERS) for r in rows))
    judge=Counter()
    maximum=Counter()
    for r in rows:
        judge.update(r['judge'])
        for d in r['paths'].values():
            for n in ('16','32'):
                for u in d['results'][n].values():
                    maximum |= Counter({q:u[q] for q in ('bytes','cells','nodes')})
                check(d['cold'+n]['covers'])
                check(d['selection'][n]['space']==d['cold'+n]['space'])
    bills,tables,contrasts,cohorts={}, {}, {}, {}
    for b in BUYERS:
        paths=[r['paths'][b] for r in rows]
        total=Counter()
        peak=Counter()
        for d in paths:
            for n in ('16','32'):
                for tag,run in [('incremental',d['selection'][n]),('fresh',d['cold'+n])]:
                    key=tag+n
                    total.update({key+'_rows':run['work']['rows'],key+'_cpu':run['cpu']})
                    peak |= Counter({key+'_rows':run['work']['rows'],key+'_cpu':run['cpu']})
            total['commands']+=len(d['paid'])*12*16
            total['replies']+=sum(len(y) for x,y in d['paid'])
            total['resets']+=len(d['paid'])
        bills[b]=dict(peak=peak,total=total)
        for k in KINDS:
            cases=[r['paths'][b] for r in rows if r['kind']==k]
            counts=np.asarray([d['counts']+[d['cold32']['count']] for d in cases])
            check(np.all(counts[:,1:]<=counts[:,:-1]) and counts.min()>=1)
            title=b+'/'+k
            cohorts[title]=dict(cases=len(cases),unique=(counts==1).sum(0).tolist(),
               low=counts.min(0).tolist(),high=counts.max(0).tolist(),
               mean=counts.mean(0).tolist())
            for n in ('16','32'):
                maps=[c['results'][n] for c in cases]
                metrics={}
                for arm in maps[0]:
                    metrics[arm]=[sum(m[arm][stat] for m in maps)
                         for stat in ('terminal','histories','rows')]
                    if arm not in ('reference','start'):
                        remaining=np.array([1-m[arm]['terminal']/128 for m in maps])
                        contrasts[title+'/'+n+'/'+arm]=remaining.reshape(8,-1).mean(1)
                tables[title+'/'+n]=metrics
    return dict(digest=digest(canonical(rows)),cases=len(rows),tables=tables,search=cohorts,
          possible_gain_pp=inference(contrasts),bills=bills,judge=judge,largest_graph=maximum,
          full_cpu=sum(r['cpu'] for r in rows),full_wall=sum(r['wall'] for r in rows),
          peak=max(r['peak'] for r in rows))


if __name__=='__main__':
    print(json.dumps(aggregate(),sort_keys=True,separators=(',',':')))
