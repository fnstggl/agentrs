"""Conditional on the archived post-search states, independently reconstruct center voting."""
from collections import Counter
from pathlib import Path
import argparse
import math
import numpy as np
from conduit.review import bank_read as bank, conduit_math as c

check=c.check


def synthetic(seed):
    check(type(seed) is int and 0<seed<1<<64,'generator state')
    limit=(1<<64)-1
    def draw():
        nonlocal seed
        x=(seed^(seed<<13))&limit
        y=x^(x>>7)
        seed=(y^(y<<17))&limit
        return seed>>32
    # Four batches. In each, eight iid and eight repeat-prone words of 16 frames.
    rows=[]
    for word in range(64):
        seq=[draw()&c.FULL]
        for _ in range(15):
            repeat=word%16>=8 and 5*draw()<(2<<32)
            seq.append(seq[-1] if repeat else draw()&c.FULL)
        rows.append(seq)
    return rows


def vote(b,seed):
    mode=b['mode']
    if not mode:
        check(seed is None and b['center']==0 and len(b['offers'])==1,'single')
        return None
    x=synthetic(seed)
    _,encoded=bank.simulate(b['offers'],mode,x,np.zeros((64,16),int))
    loss=np.array(b['errors'])
    best=loss.min()
    finalists=np.flatnonzero(loss==best).tolist()
    weights=[math.exp(-1.5*(int(v)-int(best))) for v in loss]
    costs=[]
    for idx in finalists:
        h=np.bitwise_count(encoded^encoded[idx]).sum(1).tolist()
        costs.append(sum(w*n for w,n in zip(weights,h,strict=True)))
    j=min(range(len(costs)),key=costs.__getitem__)
    check(b['center']==finalists[j],'weighted center')
    check(b['work']['picks']==len(costs)*len(loss) and
          b['work']['synthetic_votes']==len(loss)*1024,'vote count')
    return dict(chosen=finalists[j],first=finalists[0],ties=costs.count(costs[j]),
                bitstrings=c.sha(encoded.astype('<u8').tobytes()),words=c.sha(x),
                finalists=len(costs),forecasts=len(loss)*1024,comparisons=len(costs)*len(loss))


def run(root):
    receipt={}
    for schedule in ('design','uniform'):
        counts=Counter()
        records=[]
        charged=[]
        data=[c.read(root,d+'-'+schedule) for d in ('conditional','recover')]
        for t,u in zip(*data,strict=True):
            check(set(t['banks'])==set(u['banks'])=={k+'-'+str(n) for k in bank.KINDS for n in (16,32)},
                  'matched banks')
            for tag,b in sorted(t['banks'].items()):
                item=u['banks'][tag]
                identity=c.sha({k:v for k,v in b.items() if k not in ('cost','sha')})
                check(b['sha']==item['sha']==identity,'proposal identity')
                c.eligible(item['cost'])
                charged.append(item['cost']['cpu'])
                result=vote(b,item['before'])
                kind,h=tag.split('-')
                arm=t['arms'][kind+'-center'+('-cold' if h=='32' else '')]
                check(arm['work']['index']==b['center'] and
                      arm['spec']==[b['mode'],b['offers'][b['center']]],'release linkage')
                if result is None:
                    counts['single']+=1
                    continue
                counts.update(cases=1,synthetic_frames=1024,
                              comparisons=result['comparisons'],forecasts=result['forecasts'],
                              tied=result['ties']>1,changed_index=result['chosen']!=result['first'])
                if result['finalists']>1:
                    routes=bank.paths(b['offers'],b['mode'])
                    minimizing=routes[np.array(b['errors'])==min(b['errors'])]
                    counts['changed_function']+=int(np.any(routes[result['chosen']]!=routes[result['first']]))
                    counts['multiple_functions']+=int(np.any(minimizing!=minimizing[0]))
                records.append((u['g'],u['k'],tag,item['before'],identity,result))
        receipt[schedule]=dict(totals=counts,evidence=c.sha(records),recorded_replay_cpu=math.fsum(charged))
    return receipt


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    print(c.dump(run(arg.parse_args().root)).decode())
