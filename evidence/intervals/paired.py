"""Rank joint repairs using only the parent's prefix. Judge in a fresh process."""
from collections import defaultdict
from pathlib import Path
import resource
import sys
import numpy as np
import torch
from lab.paired_edits import (signals,options,joint,evaluate,SITES,K,TERMS,select,
                              fingerprint)
from lab.joint_credit import describe,initialize
from lab.interval_fit import decode,fit as local
from lab.rollup import check
from aggregate.train import key,SNAPS
from work.route import digest,canonical,commit_once
from rollup.practice import now,since
from .trial import code,load,DESIGNS,KINDS,freeze,deploy,labels,goals

LEARNED = ('live0','live100','live1000','live10000','shuffled','blind','separate')
LIMITED = (*LEARNED,'random','marginal','additive')
ARMS = ('parent','single',*LIMITED,'full')


def policies(root):
    models,keys = {},{}
    for name in LEARNED:
        if name.startswith('live'):
            mode,step = 'live',int(name[4:])//20
        else:
            mode,step = name,500
        check(step in SNAPS)
        folder = root/f'joint-{mode}'
        lock = load(folder/'lock')
        check(lock['mode']==mode and all(digest(Path(p).read_bytes())==h for p,h in lock['files'].items()))
        net = initialize(mode)
        expected = key(net) if not step else load(folder/'steps.json')[step-1]['key']
        net.load_state_dict(torch.load(folder/f'{step}.pt',weights_only=True))
        keys[name] = key(net)
        check(keys[name]==expected)
        models[name] = net.eval()
    return models,keys


def logits_for(net,x):
    with torch.inference_mode():
        return net(torch.from_numpy(x)).numpy()


def rank(logits):
    check(logits.shape==(K*K,) and np.isfinite(logits).all())
    return np.argsort(-logits,kind='stable')[:8]


def nominate(values,y,parent,ids,models):
    rng = np.random.default_rng(15296350)
    ordered = []
    bill = defaultdict(float)
    for a,b in SITES:
        t = now()
        x,marginal,additive = describe(values,y,parent,(a,b),(ids[a],ids[b]))
        bill['effects'] += since(t)[0]
        record = dict(sites=[a,b],features=digest(x.astype('<f4').tobytes()),arms={})
        for arm in LIMITED:
            t = now()
            if arm=='random':
                logits = rng.permutation(K*K)
            elif arm=='additive':
                logits = -additive
            elif arm=='marginal':
                logits = -marginal
            else:
                logits = logits_for(models[arm],x)
            best = rank(logits)
            record['arms'][arm] = dict(order=best.tolist(),scores=logits[best].tolist(),
                       digest=digest(logits.astype('<f4').tobytes()))
            bill['rank-'+arm] += since(t)[0]
        ordered.append(record)
    return ordered,dict(bill)


def pick(x,y,original,models,rebuild=False):
    t = now()
    prefix = digest(canonical([x,y]))
    check(original['prefix']==prefix)
    parent = original['graphs']['local']
    loss = original['local']['best_paid']
    check(freeze(parent['tree'])==parent)
    if rebuild:
        programs,info = local(x,y)
        check(programs['local']==parent['tree'] and original['local']==info)
    paired = dict(prefix=prefix,parent=parent,loss=loss,actions={},graphs={})
    bill = dict(prepare=since(t))
    if loss==0 or type(parent['tree']) is int:
        paired['skip'] = 'fit' if loss==0 else 'raw'
        paired['graphs'] = {name:parent for name in ARMS}
        paired['actions'] = {name:dict(paid=loss,kind='keep') for name in ARMS}
        return paired,bill
    t = now()
    tree = parent['tree']
    p = np.array([*(TERMS.index(w) for w in tree[:4]),*tree[4:]],dtype=np.int32)
    values = signals(x,len(TERMS))
    check(select(evaluate(values,y,p[None,:]))[1]==loss)
    rng = np.random.default_rng(15196350)
    ids,notes = zip(*(options(values,y,p,i,rng) for i in range(4)))
    ids = np.stack(ids)
    site = min(range(4),key=lambda j:notes[j]['loss'])
    single = p.copy()
    single[site] = notes[site]['single']
    best = notes[site]['loss']
    check(best<=loss)
    if best==loss:
        single = p.copy()
    record = dict(p=p.tolist(),ids=ids.tolist(),notes=list(notes))
    bill['single'] = since(t)
    proposals,bill['nominate'] = nominate(values,y,p,ids,models)
    record['pairs'] = proposals
    paired['lock'] = digest(canonical(record))
    paired['record'] = record
    t = now()
    slates = np.stack([joint(p,(a,b),ids[[a,b]]) for a,b in SITES])
    bill['assemble'] = since(t)
    winners = {'parent':p,'single':single}
    chosen = paired['actions']
    chosen['parent'] = dict(kind='keep',paid=loss)
    chosen['single'] = dict(kind='single' if best<loss else 'keep',paid=best)
    checks = {}
    for name in (*LIMITED,'full'):
        t = now()
        if name=='full':
            index = np.arange(len(SITES)*K*K)
        else:
            index = np.concatenate([np.sort(a['arms'][name]['order'])+j*K*K for j,a in enumerate(proposals)])
        rows = slates.reshape(-1,6)[index]
        costs = evaluate(values,y,rows)
        i,err = select(costs)
        j,idx = divmod(int(index[i]),K*K)
        action = dict(chosen['single'],errors=fingerprint(costs),first=[j,idx],
                      offer=err,both=costs[i].tolist(),evaluated=len(rows))
        winners[name] = single
        if err<best:
            winners[name] = rows[i]
            action.update(paid=err,kind='joint')
            separate = []
            for slot in SITES[j]:
                moved = p.copy()
                moved[slot] = rows[i,slot]
                separate.append(moved)
            action['singles'] = evaluate(values,y,np.stack(separate)).min(1).tolist()
        chosen[name] = action
        if name=='full':
            for arm,(ix,c) in checks.items():
                check(np.array_equal(costs[ix],c))
            paired['opportunities'] = [int((v.min(1)<best).sum()) for v in costs.reshape(6,K*K,2)]
        else:
            checks[name] = index,costs
        bill['choose-'+name] = since(t)
    for name,row in winners.items():
        t = now()
        paired['graphs'][name] = freeze(decode(row))
        bill['freeze-'+name] = since(t)
    return paired,bill


def mark(g,k,tape,locks,n):
    t = now()
    q = goals(g)
    x,y = tape['x'][:n],tape['y'][:n]
    check(labels(g,k,x)==y)
    truth = np.asarray(labels(g,k,q))
    out = dict(scores={},lock=digest(canonical(locks)),truth=digest(canonical(truth.tolist())))
    bill = dict(reference=since(t))
    for m,lock in locks.items():
        if int(m)>n:
            continue
        check(digest(canonical([x[:int(m)],y[:int(m)]]))==lock['prefix'])
        for arm,graph in lock['graphs'].items():
            t = now()
            name = arm+'-'+m
            grade = deploy(graph,x,y,q,truth)
            if int(m)==n:
                check(min(grade['errors'])==lock['actions'][arm]['paid'])
            out['scores'][name] = grade
            bill[name] = since(t)
    return out,bill


def run(root,phase,design,lo=0,hi=16):
    check(phase in ('pick','replay','grade16','grade32') and design in DESIGNS and 0<=lo<hi<=16)
    check(load(root/'fit'/design/'key')==code())
    t = now()
    files = ('intervals/paired.py','intervals/learn.py','lab/joint_credit.py','lab/paired_edits.py',
             'intervals/credit.md','intervals/joint.md','aggregate/train.py','rollup/practice.py')
    paths = dict(code(),**{f:digest(Path(f).read_bytes()) for f in files})
    base = root/'paired'
    if phase in ('pick','replay'):
        models,keys = policies(root)
        stamp = dict(files=paths,models=keys)
    else:
        stamp = load(base/'pick'/design/'key')
        check(stamp['files']==paths)
    if phase!='pick':
        check(stamp==load(base/'pick'/design/'key'))
    folder = base/phase/design
    folder.mkdir(parents=True,exist_ok=True)
    commit_once(folder/'key',canonical(stamp))
    startup = since(t)
    for g in range(lo,hi):
        for k in KINDS:
            name = f'{g}-{k}.json'
            dest = folder/name
            if dest.exists():
                continue
            t = now()
            src = load(root/'fit'/design/name)[0]
            tape = src['tape']
            if phase in ('pick','replay'):
                data,bill = {},{}
                for n,m in src['models'].items():
                    data[n],bill[n] = pick(tape['x'][:int(n)],tape['y'][:int(n)],m,models,phase=='replay')
                if phase=='replay':
                    check(data==load(base/'pick'/design/name)[0])
                    data = dict(hash=digest(canonical(data)),matched=True)
            else:
                locks = load(base/'pick'/design/name)[0]
                check(load(base/'replay'/design/name)[0]==dict(hash=digest(canonical(locks)),matched=True))
                data,bill = mark(g,k,tape,locks,int(phase[5:]))
            bill.update(total=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            if g==lo and k==KINDS[0]:
                bill['setup'] = startup
            commit_once(dest,canonical([data,bill]))
        print(phase,design,g,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3],*map(int,sys.argv[4:]))
