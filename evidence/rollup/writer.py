"""One deployment per locked early prefix. Keep inference separate from grading."""
import json
from pathlib import Path
import resource
import sys
import numpy as np
import torch
from aggregate.train import key
from lab.compose_log import write,COUNT
from lab.induce import initialize
from lab.rollup import check,build,predict,trace,orientation
from work.route import commit_once,digest,canonical
from .trial import BUYERS,KINDS,freeze,verify,verify_search,now,since,mark
from .seeded import fit

CHECKPOINTS = dict(initial=('live',0),after100=('live',5),after1000=('live',50),
                   live=('live',500),single=('single',500),shifted=('shifted',500))
ARMS = ('flat','correlation',*CHECKPOINTS)


def policies(root):
    models = {a:a for a in ARMS[:2]}
    for name,(mode,n) in CHECKPOINTS.items():
        path = root/('train-'+mode)
        model = initialize(mode)
        if n:
            model.load_state_dict(torch.load(path/f'{n}.pt',weights_only=True))
            check(key(model)==json.loads((path/'steps.json').read_bytes())[n-1]['key'])
        else:
            original = key(model)
            model.load_state_dict(torch.load(path/'0.pt',weights_only=True))
            check(key(model)==original)
        models[name] = model.eval()
    return models


def lock(x,y,model):
    check(len(x)==len(y)==16)
    bill = {}
    start = now()
    seeds,proposal = write(x,y,model,bill)
    bill['generate'] = since(start)
    start = now()
    tree,bank = fit(x,y,seeds)
    bill['native'] = since(start)
    start = now()
    src = bank['provenance']
    check(src['offered']==len(seeds)==COUNT and src['unique']==proposal['unique'])
    check(src['attempts']==bank['injected']==bank['restarts']*COUNT)
    for name in ('costs','signs'):
        for a,b in zip(src[name],proposal[name],strict=True):
            check(a==b or (a is None and not bank['restarts']))
    verify_search(x,y,bank)
    check(tree==bank['survivors'][0])
    bill['check'] = since(start)
    start = now()
    direct = freeze(seeds[proposal['winner']])
    hybrid = freeze(tree)
    bill['compile'] = since(start)
    return dict(proposal=proposal,seeds=seeds,bank=bank,direct=direct,hybrid=hybrid),bill


def answers(z):
    return digest(z.astype('<i2').tobytes())


def grade(graph,x,y,query,truth):
    t = now()
    tree = graph['tree']
    raw = build(tree).dump()
    check(freeze(tree)==graph and digest(raw.encode())==graph['sha'])
    times = dict(reload=since(t))
    t = now()
    z = predict(raw,query)
    check(np.array_equal(z,trace(tree,np.asarray(query))))
    times['apply'] = since(t)
    out = {}
    for n in (16,32):
        t = now()
        paid = predict(raw,x[:n])
        check(np.array_equal(paid,trace(tree,np.asarray(x[:n]))))
        sign,costs = orientation(paid,y[:n])
        times[f'fit{n}'] = since(t)
        t = now()
        pred = z*sign
        r = mark(pred,truth)
        r.update(answers=answers(pred),sign=sign,fit=costs,key=graph['sha'])
        out[str(n)] = r
        times[f'grade{n}'] = since(t)
    return out,times


def judge(record,x,y,query,truth):
    t = now()
    p = record['proposal']
    check(p['trees']==digest(canonical(record['seeds'])))
    check(p['winner']==int(np.argmin(p['costs'])))
    check(record['direct']['tree']==record['seeds'][p['winner']])
    check(record['hybrid']['tree']==record['bank']['survivors'][0])
    # Coverage uses signs fit on the first 16. No reselection or oracle deployment.
    target = np.asarray(query)
    z = np.stack([s*trace(tree,target) for tree,s in zip(record['seeds'],p['signs'],strict=True)])
    e = np.abs(z-truth)
    result = dict(last=(e[:,:,-1]==0).sum(1).tolist(),hits=(e==0).sum((1,2)).tolist(),
                  complete=(e.sum(2)==0).sum(1).tolist(),loss=e.sum((1,2)).tolist(),answers=answers(z))
    times = dict(coverage=since(t))
    for which in ('direct','hybrid'):
        result[which],times[which] = grade(record[which],x,y,query,truth)
    best = p['winner']
    r = result['direct']['16']
    check(all(result[q][best]==r[q] for q in ('last','hits','complete','loss')))
    check(answers(z[best])==r['answers'] and min(r['fit'])==p['costs'][best])
    check(min(result['hybrid']['16']['fit'])==record['bank']['costs'][0])
    return result,times


def run(root,buyer,lo=0,hi=16):
    check(buyer in BUYERS and 0<=lo<hi<=16 and torch.get_num_threads()==1)
    path = root/'writer'/buyer
    path.mkdir(exist_ok=True,parents=True)
    models = policies(root)
    files = ['lab/compose_log.py','lab/induce.py','rollup/writer.py','rollup/writer.md',
             'rollup/seeded.cpp','rollup/seeded.py','aggregate/train.py','work/route.py']
    code = json.loads((root/buyer/'key').read_bytes())
    code.update({p:digest(Path(p).read_bytes()) for p in files})
    check(all(digest(Path(p).read_bytes())==h for p,h in code.items()))
    spec = dict(files=code,models={a:key(models[a]) for a in CHECKPOINTS},buyer=buyer)
    commit_once(path/'key',canonical(spec))
    for g in range(lo,hi):
        for k in KINDS:
            name = f'{g}-{k}.json'
            f = path/name
            tape = json.loads((root/buyer/name).read_bytes())[0]
            x,y = tape['x'][:16],tape['y'][:16]
            prefix = digest(canonical([x,y]))
            check(prefix==tape['locks']['16']['prefix'])
            if not f.exists():
                choices,bills = {},{}
                for a,model in models.items():
                    choices[a],bills[a] = lock(x,y,model)
                commit_once(f,canonical([dict(prefix=prefix,spec=digest(canonical(spec)),arms=choices),bills]))
            frozen = json.loads(f.read_bytes())[0]
            check(frozen['spec']==digest(canonical(spec)) and frozen['prefix']==prefix)
            dest = path/f'{g}-{k}-grade.json'
            if not dest.exists():
                t = now()
                data = verify(g,k,tape)
                timing = dict(verify=since(t))
                grades = {}
                for a in ARMS:
                    grades[a],timing[a] = judge(frozen['arms'][a],*data)
                timing['peak_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                commit_once(dest,canonical([dict(lock=digest(canonical(frozen)),arms=grades),timing]))
            check(json.loads(dest.read_bytes())[0]['lock']==digest(canonical(frozen)))
            print(buyer,g,k,flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]),sys.argv[2],*map(int,sys.argv[3:]))
