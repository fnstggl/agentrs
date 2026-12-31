"""Rebuild one selected D01 object at a time, fit a clean sign, execute locally."""
import json
from pathlib import Path
import resource
import sys
import numpy as np
from lab.patch_flow import build,fit,evaluate,Program,check
from rollup.practice import now,since
from work.route import canonical,digest,commit_once
from .screen import KINDS,load,freeze
from .host import answers,reference,goals
from .review.solver import signature


def intervene(raw,model,edit):
    check(edit in ('live','cut','sham','restored'))
    if edit=='live' or not model[1]:
        return raw,None
    tree = json.loads(raw)
    ops = tree['nodes']
    candidates = [i for i,row in enumerate(ops) if row[0]=='select'
                  and ops[row[2]]==['constant',1] and ops[row[3]]==['constant',3]]
    check(len(candidates)==1)
    ix = candidates[0]
    at = ops[ix][1] if edit=='sham' else ix
    old = ops[at].copy()
    if edit=='sham':
        check(ops[at][0]=='compare')
        ops[at][1],ops[at][2] = ops[at][2],ops[at][1]
    else:
        ops[ix][2] = ops[ix][3]
    edited = Program(tree).dump()
    check(raw!=edited and len(tree['nodes'])==len(Program.load(raw).ops))
    if edit=='restored':
        previous = json.loads(edited)
        previous['nodes'][at] = old
        edited = Program(previous).dump()
        check(raw==edited)
    return edited,at


def judge(raw,x,y,queries,truth,focus):
    sign,loss = fit(raw,x,y)
    prediction = evaluate(raw,sign,queries)
    same = prediction==truth
    return dict(sha=digest(raw.encode()),size=len(raw),sign=sign,paid=loss,
                hits=int(same.sum()),focus=int(same[focus].sum()),parts=same.reshape(4,64).sum(1).tolist(),
                answers=prediction.tolist())


def check_pool(expected,pool):
    exact,short,full = [],[],[]
    a = signature(expected)
    b = signature(expected,True)
    for i,(_,m) in enumerate(pool,1):
        if m==expected:
            exact.append(i)
        if signature(m)==a:
            short.append(i)
        if signature(m,True)==b:
            full.append(i)
    return dict(exact=exact,short=short,full=full)


def deploy(g,k,n,tape,data):
    q = goals(g)
    x,y = tape['x'][:n],tape['y'][:n]
    check(y==answers(g,k,x))
    truth = np.array(answers(g,k,q))
    target,reverse = reference(g,k)
    other = 'recheck' if k=='latch' else 'latch'
    focus = truth!=answers(g,other,q) if k in KINDS[3:] else np.zeros(256,dtype=bool)
    out = dict(prefix=digest(canonical([x,y])),source=digest(canonical(data)),split=int(focus.sum()),
               truth=digest(canonical(truth.tolist())),scores={})
    for label,rec in data.items():
        name,before = label.split('-')
        m = int(before)
        if m>n:
            continue
        check(rec['prefix']==digest(canonical([x[:m],y[:m]])))
        model = rec['graph']['model']
        check(model==rec['pool'][0][1] and rec['graph']==freeze(model))
        raw = build(model).dump()
        scores = judge(raw,x,y,q,truth,focus)
        check(scores['sha']==rec['graph']['sha'])
        if m==n:
            check(min(scores['paid'])==0 and scores['sign']==reverse)
        scores.update(approval=model[1]==target[1],eligibility=model[2]==target[2],law=model[0]==target[0],
                      ranks=check_pool(target,rec['pool']))
        out['scores'][label] = scores
        if label=='live-16':
            u = np.array(scores['answers'])
            for edit in ('cut','sham','restored'):
                text,ix = intervene(raw,model,edit)
                changed = judge(text,x,y,q,truth,focus)
                z = np.array(changed['answers'])
                if edit!='cut':
                    check((z==u).all() and changed['paid']==scores['paid'])
                changed.update(edit=ix,lost=int(((u==truth)&(z!=truth)).sum()),
                               gained=int(((u!=truth)&(z==truth)).sum()))
                out['scores'][edit+'-16'] = changed
    return out


def run(root,buyer,n):
    check(n in (16,32) and buyer in ('seek','toggle','fixed','entropy'))
    inputs = root/'buy'/buyer
    src = root/'construct'/buyer
    out = root/f'execute{n}'/buyer
    out.mkdir(parents=True,exist_ok=True)
    stamp = load(src/'key')
    check(len(list(src.glob('*.json')))==80)
    check(all(digest(Path(p).read_bytes())==v for p,v in stamp['files'].items() if p!='learned'))
    lock = dict(earlier=stamp,deploy=digest(Path('receiver/deploy.py').read_bytes()))
    commit_once(out/'key',canonical(lock))
    for g in range(16):
        for k in KINDS:
            file = f'{g}-{k}.json'
            if (out/file).exists():
                continue
            t = now()
            tape = load(inputs/file)[0]['tape']
            data = load(src/file)[0]
            scores = deploy(g,k,n,tape,data)
            bill = dict(time=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            commit_once(out/file,canonical([scores,bill]))
        print(n,buyer,g,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
