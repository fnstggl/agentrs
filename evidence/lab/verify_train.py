"""Independent reader, challenge, cost, twin and checkpoint audit of the two-move pilot."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from .rollout import Agent,panel
from .schema import Step,require
from .worlds.bench import READ,press
from .cost import Meter,reconcile
from dataclasses import asdict


def audit_arm(weights,boxes):
    buyer=Agent(weights)
    exact=[]
    forced=[]
    reversed_choices=[]
    nuisance=[]
    ranked=[]
    stable=[]
    pressed=[]
    records=[]
    work=Meter()
    for b in boxes:
        start=b.reset()
        w=b.w
        col=dict(start.items)
        lamp=col[start.goal.handle][1:9]
        # Independent enumeration of explanations on the public prefix.
        choices=[]
        for j in range(6):
            for d in range(2):
                if tuple(x^d for x in col[j][1:9])==lamp:
                    choices.append((j,d))
        require(len(choices)==2)
        u,v=choices
        require(u[1]==v[1])
        signed=lambda j,d,x:((x>>j)&1)^d
        domain=[x for x in range(64) if signed(*u,x)!=signed(*v,x)]
        require(len(domain)==32 and set(domain)==set(b._domain))
        truth=[w.correct(x) for x in domain]
        def hit(t):
            return all(signed(*t,x)==(w.target^y) for x,y in zip(domain,truth))
        require(sum(map(hit,choices))==1)
        real,other=sorted(choices,key=hit,reverse=True)
        buyer.begin(start)
        d,prob=buyer.choose(start)
        chosen=d.command
        # Change the goal and no other field.
        changed=replace(start,goal=replace(start.goal,handle=6+(w.goal+1)%3))
        buyer.begin(changed)
        second,_=buyer.choose(changed)
        different=second.command
        def useful(a,g):
            if a[0]!=0:
                return False
            seq=col[a[1][0]][1:9]
            return len({x^y for x,y in zip(seq,col[g.handle][1:9])})==1
        # Symmetry controls. Flip the requested channel or only an unrelated one.
        # Neither change affects which press could be useful.
        def invert(key):
            items=tuple((k,(z[0],)+tuple(1-r if r>=0 else r for r in z[1:]))
                        if k==key else (k,z) for k,z in start.items)
            view=replace(start,items=items)
            buyer.begin(view)
            return buyer.choose(view)
        inv,ip=invert(start.goal.handle)
        sham,sp=invert(changed.goal.handle)
        reversed_choices.append(int(chosen!=inv.command))
        nuisance.append(int(chosen!=sham.command))
        stable.append(useful(chosen,start.goal) and useful(inv.command,start.goal))
        # Stronger two-command control. Average over all six random presses
        # by really stepping each, then reading and refitting.
        recover=[]
        for index in range(6):
            b.reset()
            b.step(press(index))
            sampled,_=b.step(READ)
            x=sum(a[-1]<<key for key,a in sampled.items if key<6)
            y=dict(sampled.items)[start.goal.handle][-1]
            inferred=next(t for t in choices if signed(*t,x)==y)
            recover.append(int(hit(inferred)))
        forced.append(sum(recover)/6)
        ranked.append(recover[int(np.argmax(prob[:6]))])
        pressed.append(int(chosen[0]==0))
        b.reset()
        good=useful(chosen,start.goal)
        both=good and useful(different,changed.goal)
        buyer.begin(start)
        view=start
        cost=0
        measurements=[]
        actions=[]
        while view.legal:
            decision,_=buyer.choose(view)
            if not actions:
                require(decision==d)
            actions.append(decision.command)
            after,price=b.step(decision.command)
            cost+=price
            if decision.command==READ:
                x=sum(a[-1]<<key for key,a in after.items if key<6)
                reply=dict(after.items)[start.goal.handle][-1]
                require(reply==signed(*real,x))
                measurements.append((x,reply,signed(*other,x)))
            buyer.update(Step(view,decision,after,price,not after.legal))
            view=after
        def decide(idx):
            return next(t for t in choices if all(signed(*t,row[0])==row[idx] for row in measurements))
        live=decide(1)
        crossed=decide(2)
        action=buyer.export(view)
        b.commit(action)
        require(all(action[x]==(signed(*live,x)^w.target) for x in domain))
        require(set(x for x,y in b.cases())==set(domain)-{r[0] for r in measurements})
        # Ordinary correlation control uses no hidden wiring.
        j=max(range(6),key=lambda j:abs(sum((2*x-1)*(2*y-1)
              for x,y in zip(col[j][1:9],lamp))))
        b.reset()
        b.step(press(j))
        out,_=b.step(READ)
        x=sum(a[-1]<<key for key,a in out.items if key<6)
        y=dict(out.items)[start.goal.handle][-1]
        best=next(t for t in choices if signed(*t,x)==y)
        require(hit(best))
        exact.append([int(hit(live)),cost])
        records.append([int(k) for k in (good,both,chosen!=different,actions[-1]==READ,
                                         hit(choices[0]),hit(live),hit(crossed),hit(best),real[1],
                                         good and actions[-1]==READ)])
        work.add('verification',calls=4+len(actions),steps=len(actions)+14,
                 fees=cost+245,readings=len(measurements)+7,fits=10)
    work.tick('verification')
    reconcile(work.rows,work.bill())
    vals=np.asarray(records)
    stats={k:float(x.mean()) for k,x in zip(('useful','both','different','last_sample','no_reply',
                'live','false_reply','correlation','inverted','diagnostic_sample'),vals.T)}
    stats['useful_by_polarity']=[float(vals[vals[:,8]==k,0].mean()) for k in range(2)]
    stats.update(random_press_sample=float(np.mean(forced)),rank_then_sample=float(np.mean(ranked)),
                 flip_goal_choice=float(np.mean(reversed_choices)),flip_decoy_choice=float(np.mean(nuisance)),
                 useful_both_polarities=float(np.mean(stable)),pressed=float(np.mean(pressed)))
    stats['work']=asdict(work.bill())
    return stats,np.array(exact)


def verify(folder,i):
    data=[json.loads(s) for s in (folder/f'{i}.jsonl').read_text().splitlines()]
    require(len(data)==2 and data[0]['snapshots'][0]==data[1]['snapshots'][0])
    result=[]
    for flag,row in enumerate(data):
        require(row['seed']==i and row['shuffled']==bool(flag))
        require(row['size']==128)
        for s in row['snapshots']:
            k=s['k']
            with np.load(folder/f'policy_{i}_{flag}_{k}.npz',allow_pickle=False) as saved:
                weights={key:saved[key] for key in saved}
            digest=sha256()
            for key in sorted(weights):
                digest.update(key.encode())
                digest.update(weights[key].tobytes())
            require(digest.hexdigest()==s['hash'])
        stats,points=audit_arm(weights,panel(200000000+i*2000,128,2))
        ok,cost=points.T
        s=row['snapshots'][-1]
        require(stats['live']==s['quality'] and s['price']==cost.mean())
        require(np.packbits(ok.astype(np.uint8)).tobytes().hex()==s['solved'])
        require(abs((ok-cost/1000).mean()-s['net'])<1e-10)
        result.append(dict(seed=i,shuffled=bool(flag),**stats))
    return result


if __name__=='__main__':
    import sys
    for i in range(int(sys.argv[2]),int(sys.argv[3])):
        for row in verify(Path(sys.argv[1]),i):
            print(json.dumps(row,separators=(',',':')),flush=True)
