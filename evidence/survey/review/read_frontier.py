"""Independent evidence readback of two excess-price cycle experiments."""
from collections import Counter
from itertools import product
from pathlib import Path
import argparse
import numpy as np

if __package__:
    from . import survey_math as a
    from . import read_survey as u
    from .read_deploy import metric
else:
    import survey_math as a
    import read_survey as u
    from read_deploy import metric


def cycle():
    # Every sequence of 24 southward steps incurs two fewer eastward steps
    # than its length. Derive starts directly without stepping through paths.
    commands=[q for j in range(288) for q in (2 if j%24==23 else 0,1)]
    def start(i):
        return 24*(i%24)+(i-2*(i//24))%24
    forward=[[start(i)]+commands[2*i:2*i+12] for i in range(0,288,6)]
    reverse=[[start(i+6)]+[v^2 for v in commands[2*i:2*i+12][::-1]] for i in range(0,288,6)]
    pos=a.locations(forward)
    a.check(np.unique(pos[:,:12]).size==576 and
            np.array_equal(pos[:,::-1],a.locations(reverse)),'cycle')
    return forward,reverse


def options(x,y):
    d=np.abs(y)
    choices=u.compact(x,d)
    for k,(mode,label,_) in u.laws(x,d).items():
        a.check(mode['free']==0 and mode['visits']==576,'cycle coverage')
        if min(label)!=max(label):
            choices.append(dict(kind=k,field=(label<0).astype(int).tolist()))
    return choices


def distinguishing(choices):
    if len(choices)==1:
        return [0]*13
    tests=[list(q) for q in product(range(576),range(4),range(4))]
    seen=np.zeros(len(tests),int)
    keep=np.ones(len(tests),bool)
    for model in choices:
        first,last=a.predict(model,tests).T
        indicator=1<<((first-1)*2+last-1)
        keep&=(indicator&seen)==0
        seen|=indicator
    return tests[int(np.flatnonzero(keep)[0])]+10*[0]


def run(root):
    goals=u.read_goals(root)
    data=u.archive(root,'frontier')
    forward,reverse=cycle()
    counts=Counter()
    for record,g in zip(data,goals,strict=True):
        spec,s=a.source(record['g'],record['k'])
        counts['cases']+=1
        for n in (51,98):
            entry=record[str(n)]
            x,y=entry['x'],entry['y']
            a.check(len(x)==len(y)==n and entry['sign']==s and entry['prices']==a.fees(n),'excess order count')
            for j,w in enumerate(x):
                a.word(w,12,j)
            a.check(x[:50]==a.OPENING+forward and a.sha([x,y])==entry['sha'],'forward identity')
            a.check(a.canonical((s*a.predict(spec,x)).tolist())==a.canonical(y),'excess observations')
            if n==51:
                candidates=options(x[:50],y[:50])
                counts['branches_'+str(len(candidates))]+=1
                a.check(x[50]==distinguishing(candidates),'conditional final query')
            else:
                a.check(x[50:]==reverse,'backwards sweep')
            a.check(options(x,y)==[entry['spec']],'excess selection')
            model,bill=a.parse(entry['raw'])
            a.check(model==entry['spec'] and bill['hash']==entry['artifact'],'excess bytes')
            tr=a.execute(entry['raw'],x)
            z=a.execute(entry['raw'],g['x'])
            score=metric(tr,z,y,np.asarray(g['y']),True)
            a.check(score==entry['score'] and score['hits']==3072 and score['paid_wrong']==0,'excess grades')
            a.check(set(entry['costs'])=={'trial','emit','paid','fresh','score'},'bills')
            for c in entry['costs'].values():
                u.cost(c)
            counts['actions_'+str(n)]+=entry['prices']['actions']
            counts['hits_'+str(n)]+=score['hits']
    return dict(sha=a.sha(data),summary=counts)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    args=p.parse_args()
    print(a.canonical(run(args.root)).decode())
