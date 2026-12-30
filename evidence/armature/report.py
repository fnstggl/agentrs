"""Aggregate all paired draws. First loss refers to the generating discrete path."""
from collections import Counter
import base64
import json
import lzma
from pathlib import Path
import numpy as np
from lab.graph import check
from rheology.report import inference
from .fixture import KINDS
from .experiment import BUYERS,GROUPS
from .projection import decode
from .host import answer

ROOT=Path(__file__).parent


def read(h):
    raw=(ROOT/f'pilot-{h}.xz.b64').read_bytes()
    rows=list(map(json.loads,lzma.decompress(base64.b64decode(raw.strip(),validate=True)).splitlines()))
    check([(r['group'],r['kind']) for r in rows]==[(h,k) for k in KINDS])
    return rows


def collisions(row):
    # The original representation ignores the order of opposite pulses when
    # reset at the same angle. The new drive may take up play.
    tally=dict(changed=0,incompatible=0)
    first=None
    for m in range(6):
        tapes=[[m,m+6],[m+6,m]]
        def compare(g):
            a,b=[answer(g,row['offset'],w)[-1] for w in tapes]
            return max(abs(i-j) for i,j in zip(a,b)),[a,b]
        check(compare(row['old'])[0]==0)
        d,tips=compare(row['target'])
        tally['changed']+=int(d>0)
        tally['incompatible']+=int(d>2)
        if d>2 and first is None:
            first=[tapes,tips]
    return dict(tally,first=first)


def report():
    rows=[r for h in GROUPS for r in read(h)]
    costs=Counter()
    peak=Counter()
    for r in rows:
        costs.update({'judge_'+k:v for k,v in r['judge'].items()})
        costs.update(dict(cpu=r['cpu'],wall=r['wall']))
        peak |= Counter(dict(rss_kb=r['peak']))
        check(set(r['paths'])==set(BUYERS))
        for p in r['paths'].values():
            log=p['session']
            costs.update(dict(resets=len(p['paid']),pulses=len(p['paid'])*6,
                              readings=len(p['paid'])*7,buy_cpu=log['cpu'],query_steps=log['steps']))
            check(len(log['commits'])==8)
            for j in (log['prefix'],*p['solves'].values()):
                costs.update(dict(join=j['join']['work'],capped=j['join']['capped'],check_steps=j['steps']))
                peak |= Counter(dict(join=j['join']['work'],support=j['count']))
            for n,z in p['solves'].items():
                costs.update(dict(solve_cpu=z['solve_cpu'],vote_steps=z['vote']['steps']))
                for key in ('beam','random','library'):
                    costs.update({key+'_steps':z[key]['steps'],key+'_cpu':z[key]['cpu']})
                for score in p['scores'][n].values():
                    peak |= Counter(dict(bytes=score['bytes']))
    contrasts={}
    tables={}
    for k in KINDS:
        subset=[r for r in rows if r['kind']==k]
        for b in BUYERS:
            labels=k+'/'+b
            paths=[r['paths'][b] for r in subset]
            support=np.array([[x['n'] for x in p['session']['commits']]+[p['session']['n']]
                               for p in paths])
            check(np.all(np.diff(support)<=0))
            title=tables[labels]=dict(unique=(support==1).sum(0).tolist(),
                           low=support.min(0).tolist(),high=support.max(0).tolist())
            for n in ('16','32'):
                scores=[p['scores'][n] for p in paths]
                summary={}
                for key in scores[0]:
                    check(all(set(s)==set(scores[0]) for s in scores))
                    summary[key]={name:sum(s[key][name] for s in scores) for name in
                                    ('correct','exact','perfect','positions','total_distance')}
                    contrast=labels+'/'+n+'/'+key
                    ref='first' if n=='16' else 'first32'
                    contrasts[contrast]=[(s[key]['correct']-s[ref]['correct'])/128 for s in scores]
                if k in KINDS[:2]:
                    for name in ('beam','random'):
                        lost=Counter()
                        for r,p in zip(subset,paths):
                            path=list(decode(r['target']))
                            z=p['solves'][n][name]
                            i=next((i for i,v in enumerate(z['levels'],1)
                                    if path[:i] not in v['paths']),0)
                            lost[str(i)]+=1
                        summary[name+('_loss' if n=='16' else '32_loss')]=dict(lost)
                title[n]=summary
    return dict(totals=dict(costs),maximum=dict(peak),groups=len(GROUPS),tables=tables,
         play=[collisions(r) for r in rows if r['kind']=='play'],contrasts=inference(contrasts))


if __name__=='__main__':
    print(json.dumps(report(),sort_keys=True,separators=(',',':')))
