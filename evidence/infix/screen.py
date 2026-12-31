"""Locked early decision, two inquiry paths, then independent terminal execution."""
from pathlib import Path
from random import Random
import json
import resource
import sys
import numpy as np
from lab.infix import build,results,orientation,apply_head,check
from rollup.practice import now,since
from work.route import canonical,digest,commit_once
from .condition import BASIC,choose
from .host import port,word,draw,goals,answers,KINDS
from .review.calibrate import identify


def load(p):
    return json.loads(Path(p).read_bytes())


def fixed():
    rng = Random(15996350)
    return [[1]]+[word(1,(i,5)) for i in range(21)]+[draw(rng,5) for _ in range(10)]


class Meter:
    def __init__(self,ask):
        self.x,self.y,self.keys = [],[],[]
        self.ask = ask

    def buy(self,w):
        self.keys.append(digest(canonical([self.x,self.y,w])))
        value = self.ask(w)
        self.x.append(w[:])
        self.y.append(value)
        return value

    def data(self):
        size = sum(map(len,self.x))
        return dict(x=self.x,y=self.y,keys=self.keys,tokens=size,buttons=size-len(self.x),
                    replies=len(self.x),resets=len(self.x))


def freeze(model):
    vm = build(model)
    raw = vm.dump().encode()
    return dict(model=model,sha=digest(raw),size=len(raw),nodes=len(vm.ops),cells=len(vm.initial))


def decision(x,y,construct=None):
    from .review.prior import predict,fit
    t = now()
    selected,direct,record = choose(x,y,predict)
    bill = dict(conditional=since(t))
    graphs = dict(start=BASIC,fixed=direct,conditional=selected)
    # The separate solver uses its own tie order and profile distribution.
    t = now()
    candidates,stats = fit(x,y)
    bill['native'] = since(t)
    check(not stats['fallback'] and set(stats['flags'])=={record['flag']})
    check(all(min(err)==0 for err in stats['errors']))
    for part in stats['strata']:
        val = record['strata'][part['style']]['count'] if part['reverse']==record['flag'] else 0
        check(part['count']==val if part['complete'] else part['count'] is None)
    graphs['native'] = candidates[0]
    native = dict(proposals=digest(canonical(candidates)),count=len(candidates),
                  decisions={k:digest(canonical(stats[k])) for k in
                             ('agreement','flags','errors','masses','weights')},
                  chosen=[stats[k][0] for k in ('agreement','weights')],
                  **{k:stats[k] for k in ('complete','canonical','total_mass','paid_checks',
                                        'mock_rollouts','full_support','strata')})
    if construct is not None:
        graphs['decoded'] = construct
        check((predict([construct],[record['flag']],x)[0]==y).all())
    t = now()
    locks = {arm:freeze(model) for arm,model in graphs.items()}
    bill['lock'] = since(t)
    return dict(prefix=digest(canonical([x,y])),graphs=locks,prior=record,native=native),bill


def acquire(g,k):
    t = now()
    baseline = Meter(port(g,k))
    schedule = fixed()
    for w in schedule[:16]:
        baseline.buy(w)
    bill = dict(opening=since(t))
    lock,bill['first'] = decision(baseline.x,baseline.y)
    first = digest(canonical(lock))
    t = now()
    for w in schedule[16:]:
        baseline.buy(w)
    bill['tail'] = since(t)
    t = now()
    active = Meter(port(g,k))
    model,reverse,copy = identify(active.buy,all_keys=False)
    check(reverse==lock['prior']['flag'] and copy==dict(x=active.x,y=active.y))
    check(active.data()['keys'][:16]==baseline.data()['keys'][:16] and active.y[:16]==baseline.y[:16])
    check(len(active.x)<=32)
    bill['decode'] = since(t)
    data = dict(early=lock,lock=first)
    for name,b,solution in [('fixed',baseline,None),('active',active,list(model))]:
        fresh,bill[name] = decision(b.x,b.y,solution)
        data[name] = dict(tape=b.data(),late=fresh)
    check(first==digest(canonical(lock)))
    return data,bill


def grade(lock,x,y,tests,truth):
    check(freeze(lock['model'])==lock)
    raw = build(lock['model']).dump()
    z = results(raw,x)
    reverse,loss = orientation(z,y)
    reply = apply_head(results(raw,tests),reverse)
    return dict(sha=lock['sha'],loss=loss,reverse=reverse,answers=reply.tolist(),
                hits=int((reply==truth).sum()),mae_sum=int(np.abs(reply-truth).sum()))


def judge(g,k,data,phase):
    t = now()
    tests = goals(g)
    truth = np.array(answers(g,k,tests))
    check(data['lock']==digest(canonical(data['early'])))
    summary = dict(commit=digest(canonical(data)),truth=digest(canonical(truth.tolist())),scores={})
    bill = dict(reference=since(t))
    sources = ['fixed'] if phase=='16' else ['fixed','active']
    for name in sources:
        tape = data[name]['tape']
        x,y = tape['x'][:int(phase)],tape['y'][:int(phase)]
        check(y==answers(g,k,x))
        choices = [('early',data['early'],16)]
        if phase=='32':
            choices.append(('late',data[name]['late'],len(x)))
        for when,lock,seen in choices:
            check(lock['prefix']==digest(canonical([x[:seen],y[:seen]])))
            for arm,chosen in lock['graphs'].items():
                t = now()
                tag = f'{name}-{when}-{arm}'
                r = grade(chosen,x,y,tests,truth)
                if seen==len(x) and arm in ('conditional','native','decoded'):
                    check(min(r['loss'])==0)
                summary['scores'][tag] = r
                bill[tag] = since(t)
    return summary,bill


def code():
    files = ('infix/plan.md','infix/screen.md','infix/screen.py','infix/condition.py',
             'infix/host.py','infix/review/calibrate.py','infix/review/prior.py','infix/review/prior.cpp',
             'lab/infix.py','lab/integer_batch.py','lab/graph.py','bookflow/compile.py','rollup/practice.py')
    return {f:digest(Path(f).read_bytes()) for f in files}


def run(root,phase,lo=0,hi=16):
    check(phase in ('acquire','16','32') and 0<=lo<hi<=16)
    folder = root/phase
    folder.mkdir(parents=True,exist_ok=True)
    stamp = code()
    if phase!='acquire':
        check(load(root/'acquire'/'key')==stamp)
    commit_once(folder/'key',canonical(stamp))
    for g in range(lo,hi):
        for k in KINDS:
            name = f'{g}-{k}.json'
            path = folder/name
            if path.exists():
                continue
            t = now()
            if phase=='acquire':
                output,bill = acquire(g,k)
            else:
                output,bill = judge(g,k,load(root/'acquire'/name)[0],phase)
            bill.update(total=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            commit_once(path,canonical([output,bill]))
        print(phase,g,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],*map(int,sys.argv[3:]))
