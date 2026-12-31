"""Commit inference before separate processes see deployment cases or answers."""
import json
from pathlib import Path
import resource
import sys
import numpy as np
from lab.graph import check
from lab.capture import build
from lab.rollup import predict
from work.route import canonical,digest,commit_once
from .control import DESIGNS,acquire,deploy,streams,inspect,freeze,now,since
from .host import KINDS,port,goals,labels,witness


def fingerprint():
    sources = ['capture/'+s for s in ('plan.md','screen.md','axis.md','host.py','control.py',
        'benchmark.py','fixed.py','search.cpp','search.py')]
    sources += ['lab/'+s for s in ('capture.py','rollup.py','integer_batch.py','graph.py')]
    sources += ['bookflow/compile.py','work/route.py','rollup/trial.py']
    return {s:digest(Path(s).read_bytes()) for s in sources}


def load(p):
    return json.loads(p.read_bytes())


def prefix(tape,n):
    x,y = tape['x'][:n],tape['y'][:n]
    seal = digest(canonical([x,y]))
    check(seal==tape['locks'][str(n)]['prefix'])
    return x,y,seal


def extended(tape,solver):
    result,costs = {},{}
    for n in (16,32):
        x,y,h = prefix(tape,n)
        start = now()
        t,bank = solver(x,y,scale=10)
        costs[f'search{n}'] = since(start)
        start = now()
        check(t==inspect(x,y,bank))
        result[n] = dict(bank=bank,graph=freeze(t),prefix=h)
        costs[f'check_freeze{n}'] = since(start)
    return result,costs


def acquire_all(root,design,lo,hi):
    from .search import fit
    folder = root/design
    folder.mkdir(parents=True,exist_ok=True)
    code = fingerprint()
    if design=='extended':
        check(load(root/'active'/'key')==code)
    commit_once(folder/'key',canonical(code))
    for g in range(lo,hi):
        for k in (KINDS if design!='extended' else KINDS[3:]):
            name = f'{g}-{k}.json'
            dest = folder/name
            if not dest.exists():
                if design=='extended':
                    record,cost = extended(load(root/'active'/name)[0],fit)
                else:
                    record,cost = acquire(port(g,k),design,*streams(g,design),fit)
                cost['peak_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                commit_once(dest,canonical([record,cost]))
        print(design,g,flush=True)


def grade(g,k,tape,cap,extra=None):
    start = now()
    x,y,seal = prefix(tape,cap)
    check(labels(g,k,x)==y)
    q = goals(g)
    truth = np.asarray(labels(g,k,q))
    t,s = witness(g,k)
    raw = build(t).dump()
    check((s*predict(raw,x)).tolist()==y)
    check(np.array_equal(s*predict(raw,q),truth))
    data = dict(prefix=seal,truth=digest(canonical(truth.tolist())),scores={})
    charges = dict(host=since(start))
    for n in (16,32):
        if n>cap:
            continue
        visible,observed,signature = prefix(tape,n)
        if extra is None:
            graphs = dict(tape['locks'][str(n)]['graphs'])
            bank = tape['bank'][str(n)]
        else:
            item = extra[str(n)]
            check(item['prefix']==signature)
            graphs = dict(extended=item['graph'])
            bank = item['bank']
        best = inspect(visible,observed,bank)
        check(best==graphs['search' if extra is None else 'extended']['tree'])
        if n==cap and extra is None:
            graphs['witness'] = freeze(t)
        for arm,graph in graphs.items():
            key = f'{arm}-{n}'
            start = now()
            result = deploy(graph,x,y,q,truth)
            if arm in ('search','extended') and n==cap:
                check(min(result['errors'])==bank['costs'][0])
            if arm=='witness':
                check(min(result['errors'])==0)
            data['scores'][key] = result
            charges[key] = since(start)
    charges['peak_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return data,charges


def score_all(root,design,cap,lo,hi):
    folder = root/design
    check(load(folder/'key')==fingerprint())
    stage = root/f'judge{cap}'/design
    stage.mkdir(exist_ok=True,parents=True)
    commit_once(stage/'key',canonical(fingerprint()))
    for g in range(lo,hi):
        for k in (KINDS if design!='extended' else KINDS[3:]):
            name = f'{g}-{k}.json'
            dest = stage/name
            if dest.exists():
                continue
            record = load(folder/name)[0]
            if design=='extended':
                base = load(root/'active'/name)[0]
                result = grade(g,k,base,cap,record)
            else:
                result = grade(g,k,record,cap)
            commit_once(dest,canonical(result))
        print(design,cap,g,flush=True)


def run(root,mode,design,lo=0,hi=16):
    check(design in (*DESIGNS,'extended') and 0<=lo<hi<=16)
    if mode=='fit':
        acquire_all(root,design,lo,hi)
    else:
        check(mode in ('16','32'))
        score_all(root,design,int(mode),lo,hi)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3],*map(int,sys.argv[4:]))
