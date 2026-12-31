"""Generic public consumption of six-item gating and fresh deployments."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import numpy as np
if __package__:
    from . import gate_math as g
else:
    import gate_math as g
m=g.m
r=g.r
check=m.check


def one(t,release,grades,stats):
    truth,h,internal=r.validate(t,stats)
    keys=m.future(t['g'])
    gold=h^m.simulate(truth,keys)
    check(t['sha']==release['sha']==grades['sha'] and not grades['extras'] and
          set(release['arms'])==set(grades['arms']),'coverage')
    check(m.sha(keys.astype('<i4').tobytes())==grades['goal'] and
          m.sha(gold.tobytes())==grades['gold'],'future panel')
    m.eligible(grades['cost'])
    memo={}
    replies={}
    for name,issue in release['arms'].items():
        cold=name.endswith('-cold')
        cap=32 if cold else 16
        check(issue['prefix']==m.sha([t['x'][:cap],t['y'][:cap]]),'program input')
        records=grades['arms'][name]
        check(set(records)==({'32'} if cold else {'16','32'}),'release')
        spec=issue['spec']
        key=issue['sha']
        if key not in memo:
            paid,output=g.replay(issue,t['x'],keys,stats)
            sep=g.proof(truth,spec)
            if not sep:
                check(np.array_equal(internal,paid) and np.array_equal(output^h,gold),'alias')
            memo[key]=issue,paid,output,len(sep or [])
        other,paid,output,length=memo[key]
        check(all(issue[v]==other[v] for v in ('raw','bytes','spec','nodes','cells','charge')),
              'repeated deployment')
        amount=spec[2].bit_count() if len(spec)==3 else (6 if spec[0] in (2,3) else 0)
        stats.update(releases=1,release_cpu=issue['cost']['cpu'])
        for k,row in records.items():
            n=int(k)
            level='fresh' if cold else 'initial' if n==16 else 'frozen'
            values=r.score(t,issue,row,n,paid,output,gold,stats)
            replies[name.removesuffix('-cold'),level]=values+[
                amount,int(length==0),length,int(np.sum((output^h)!=gold)),
                int(np.sum(paid[:n]!=internal[:n]))]
    return replies


def run(root,buyers,stage):
    output={}
    for buyer in buyers:
        stats=Counter()
        results=defaultdict(list)
        data=[m.read(root,key+'-'+buyer) for key in ('buy',stage,'grade-'+stage)]
        for t,issue,grades in zip(*data,strict=True):
            try:
                results[t['k']].append(one(t,issue,grades,stats))
            except Exception as e:
                raise ValueError((buyer,t['g'],t['k'])) from e
        output[buyer]=dict(stats=stats,cells={k:r.summary(v) for k,v in results.items()})
    return dict(fields=('hits exact tail floor met paid_errors enabled equivalent shortest '
                        'internal_errors clean_paid_errors').split(),stage=stage,buyers=output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--stage',default='gates')
    p.add_argument('--buyers',nargs='+',default=('plain','active'))
    opt=p.parse_args()
    print(m.canonical(run(opt.root,opt.buyers,opt.stage)).decode())
