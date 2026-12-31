"""Counterfactual legal purchases at fixed prices, separated from subsequent grading."""
from collections import defaultdict,Counter
from pathlib import Path
import resource
import sys
import numpy as np
from lab.infix import orientation,apply_head
from lab.prefill import probe,results,check
from lab.sparse_writes import build,dispatch
from work.route import canonical,digest,commit_once
from rollup.practice import now,since
from .inquiry import Port,charges
from .host import goals,answers,port
from .select import select,freeze,recover,revision
from .screen import BUYERS,KINDS,load


def alternatives(x):
    seen = defaultdict(list)
    for q in x[2:16]:
        seen[len(q)].append(q)
    replay,zero = x[:16],x[:16]
    count = Counter()
    for q in x[16:]:
        n = len(q)
        available = seen[n]
        if available:
            replay.append(available[count[n]%len(available)])
            count[n] += 1
        else:
            replay.append(probe([(0,0)]*(n-3),x[2][-1]-154))
            count['substitutes'] += 1
        zero.append(q[:1]+[v-v%7 for v in q[1:-2]]+q[-2:])
    arms = dict(replay=replay,zero=zero)
    for i in range(24,32):
        w = x[i]
        new = [7*(1+(v//7)%21)+v%7 for v in w[1:-2]]
        arms[str(i+1)] = x[:i]+[w[:1]+new+w[-2:]]+x[i+1:]
    for a in arms.values():
        check(a[:16]==x[:16] and charges(a)==charges(x))
    return arms,count['substitutes']


def choose(net,x,y):
    model,stats = select(x,y,net,'live',dispatch(x,y))
    return dict(prefix=digest(canonical([x,y])),graph=freeze(model),stats=stats)


def choices(root,b,g,k,net):
    file = f'{g}-{k}.json'
    t = load(root/'buy'/b/file)[0]['tape']
    old = load(root/'select'/b/file)[0]
    x,y = t['x'],t['y']
    check(digest(canonical(t))==old['tape'])
    picked = {}
    for n in (16,24,32):
        item = choose(net,x[:n],y[:n])
        if n!=24:
            orig = old['locks'][str(n)]
            check(item['graph']==orig['graphs']['live'] and item['stats']==orig['stats']['live'])
            check(item['prefix']==orig['prefix'])
        picked[str(n)] = item
    arms,sub = alternatives(x)
    for a,questions in arms.items():
        device = Port(port(g,k))
        for word in questions:
            device.buy(word)
        history = device.tape()
        check(history['x']==questions and history['bill']==t['bill'] and history['y'][:16]==y[:16])
        item = choose(net,questions,history['y'])
        if a.isdigit():
            j = int(a)-1
            check(all(q==x[i] and history['y'][i]==y[i] for i,q in enumerate(questions) if i!=j))
            check(questions[j]!=x[j])
        item.update(y=history['y'],events=digest(canonical(history['events'])),bill=history['bill'])
        picked[a] = item
    return dict(tape=old['tape'],picks=picked,substitutes=sub)


def grade(root,b,g,k,src):
    file = f'{g}-{k}.json'
    t = load(root/'buy'/b/file)[0]['tape']
    old = load(root/'judge32'/b/file)[0]
    check(digest(canonical(t))==src['tape'])
    tests = goals(g)
    truth = np.asarray(answers(g,k,tests))
    arms,_ = alternatives(t['x'])
    out = {}
    for name,entry in src['picks'].items():
        x = arms[name] if name in arms else t['x'][:int(name)]
        y = entry['y'] if name in arms else t['y'][:int(name)]
        check(entry['prefix']==digest(canonical([x,y])) and answers(g,k,x)==y)
        raw = build(entry['graph']['model']).dump()
        check(entry['graph']['sha']==digest(raw.encode()))
        rev,cost = orientation(results(raw,x),y)
        z = apply_head(results(raw,tests),rev)
        if name=='32':
            check(z.tolist()==old['scores']['live-32']['answers'])
        out[name] = dict(sha=entry['graph']['sha'],paid=cost,flag=rev,hits=int((z==truth).sum()),
                         answers=z.tolist())
    return dict(lock=digest(canonical(src)),truth=digest(canonical(truth.tolist())),grades=out)


def run(root,phase):
    check(phase in ('controls','consequences'))
    stamp = revision()
    for f in ('prefill/late.py','prefill/late.md','prefill/judge.py'):
        stamp[f] = digest(Path(f).read_bytes())
    folder = root/phase
    folder.mkdir(exist_ok=True,parents=True)
    commit_once(folder/'key',canonical(stamp))
    if phase=='controls':
        net = recover(root)
    else:
        check(load(root/'controls/key')==stamp)
        check(len(list((root/'controls').glob('*.json')))==240)
    for b in BUYERS:
        for g in range(16):
            for k in KINDS:
                file = f'{b}-{g}-{k}.json'
                if (folder/file).exists():
                    continue
                t = now()
                if phase=='controls':
                    data = choices(root,b,g,k,net)
                else:
                    data = grade(root,b,g,k,load(root/'controls'/file)[0])
                bill = dict(time=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                commit_once(folder/file,canonical([data,bill]))
            print(b,phase,g,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
