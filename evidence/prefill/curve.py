"""Post hoc acquisition curve at the original Information prefixes, including no observations."""
from pathlib import Path
import sys
import numpy as np
from work.route import canonical,digest
from lab.infix import orientation,apply_head
from lab.prefill import check,results
from lab.sparse_writes import empty,build,dispatch
from .inquiry import charges
from .host import goals,answers,KINDS
from .screen import load
from .select import recover,select

BUDGETS = (0,1,2,4,8,16,32)
POLICIES = ('base','short','mid','live','blind','certain')


def choice(net,arm,x,y):
    if len(y)<2:
        return empty()
    return select(x,y,net,arm,dispatch(x,y))[0]


def curve(root):
    nets = recover(root)
    per_group,bill = {},{}
    for g in range(16):
        q = goals(g)
        for k in KINDS:
            name = f'{g}-{k}.json'
            tape = load(root/'buy/information'/name)[0]['tape']
            series = {}
            for n in BUDGETS:
                x,y = tape['x'][:n],tape['y'][:n]
                if n>=16:
                    locks = load(root/'select/information'/name)[0]['locks'][str(n)]['graphs']
                for arm in POLICIES:
                    model = choice(nets,arm,x,y)
                    raw = build(model).dump()
                    flag,paid = orientation(results(raw,x),y) if n else (False,[0,0])
                    if n>=16:
                        check(locks[arm]['sha']==digest(raw.encode()))
                    series[n,arm] = raw,flag,paid
                bill[f'{g}.{k}.{n}'] = charges(x)
            truth = np.array(answers(g,k,q))
            for arm in POLICIES:
                rows = []
                for n in BUDGETS:
                    raw,flag,paid = series[n,arm]
                    z = apply_head(results(raw,q),flag)
                    if n>=16:
                        saved = load(root/f'judge{n}/information'/name)[0]['scores'][arm+'-'+str(n)]
                        check(z.tolist()==saved['answers'])
                    rows.append([int((z==truth).sum()),digest(raw.encode()),flag,paid])
                per_group.setdefault(f'{k}.{arm}',[]).append(rows)
    stats = {}
    for label,groups in per_group.items():
        z = np.array([[p[0] for p in row[:-1]] for row in groups])
        solved = z*5>=4*128
        seen = solved.any(1)
        cost = np.where(seen,np.asarray(BUDGETS[:-1])[solved.argmax(1)],16)
        stats[label] = dict(early=z.sum(0).tolist(),first_count=np.bincount(
            solved[seen].argmax(1),minlength=6).tolist(),censored=int((~seen).sum()),
            mean_capped=float(cost.mean()),new32=sum(row[-1][0] for row in groups))
    return dict(steps=BUDGETS,bill=bill,stats=stats,groups=per_group)


if __name__=='__main__':
    print(canonical(curve(Path(sys.argv[1]))).decode())
