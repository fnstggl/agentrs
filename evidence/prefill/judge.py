"""Isolated refits and scoring of immutable selective assignment programs."""
from pathlib import Path
import resource
import sys
import numpy as np
from work.route import canonical,commit_once,digest
from rollup.practice import now,since
from lab.infix import apply_head,orientation
from lab.prefill import results,check
from lab.sparse_writes import build,empty,membership
from lab.graph import Program
from .host import goals,reference,answers
from .screen import BUYERS,KINDS,load,links
from .select import revision,freeze,ARMS
from .evaluate import surgery,contrasts


def intervene(raw,saved,x,y,q,truth,control):
    out = {}
    for name,edited in surgery(raw).items():
        v = results(edited,x)
        flag,errors = orientation(v,y)
        z = apply_head(results(edited,q),flag)
        pairs = contrasts(x,y,apply_head(v,flag))
        if name=='cut':
            check(pairs[1:]==[0,0])
            check(v.tolist()==results(control,x).tolist())
            check(z.tolist()==apply_head(results(control,q),flag).tolist())
        else:
            check(z.tolist()==saved['answers'] and flag==saved['flag'] and errors==saved['paid'])
            check(v.tolist()==results(raw,x).tolist())
        out[name] = dict(sha=digest(edited.encode()),size=len(edited),nodes=len(Program.load(edited).ops),
                         flag=flag,paid=errors,hits=int((z==truth).sum()),answers=z.tolist(),pairs=pairs)
    return out


def measure(g,k,tape,locks,n):
    t = now()
    x,y = tape['x'][:n],tape['y'][:n]
    check(len(x)==len(y)==n and answers(g,k,x)==y)
    q = goals(g)
    truth = np.array(answers(g,k,q))
    expected,rev = reference(g,k)
    relation = links(expected)
    data = dict(lock=digest(canonical(locks)),truth=digest(canonical(truth.tolist())),scores={},surgery={})
    bill = dict(reference=since(t))
    for m,lock in locks.items():
        if int(m)>n:
            continue
        check(lock['prefix']==digest(canonical([x[:int(m)],y[:int(m)]])))
        check(set(lock['graphs'])==set(ARMS))
        for arm,graph in lock['graphs'].items():
            t = now()
            z = graph['model']
            raw = build(z).dump()
            check(freeze(z)==graph and digest(raw.encode())==graph['sha'])
            v = results(raw,x)
            flag,costs = orientation(v,y)
            first = np.flatnonzero(apply_head(v,rev)!=y)
            output = apply_head(results(raw,q),flag)
            active = np.array(z[2])>0
            edges = membership(z)
            mode = int((active&(np.array(z[1])==(k=='total'))).sum()) if k in KINDS[3:] else 0
            score = dict(sha=graph['sha'],flag=flag,paid=costs,hits=int((output==truth).sum()),
                         loss=int(np.abs(output-truth).sum()),answers=output.tolist(),
                         correct=int((edges&relation).sum()),extra=int((edges&~relation).sum()),
                         missing=int((~edges&relation).sum()),mode=mode,active=int(active.sum()),
                         first=1+int(first[0]) if len(first) else None)
            if arm in ('partial','large') and int(m)==n:
                check(lock['stats'][arm]['errors']==costs)
            name = arm+'-'+m
            data['scores'][name] = score
            bill[name] = since(t)
            if arm=='live':
                t = now()
                data['surgery'][m] = intervene(raw,score,x,y,q,truth,build(empty(z[0])).dump())
                bill['surgery-'+m] = since(t)
    return data,bill


def run(root,buyer,n):
    check(buyer in BUYERS and n in (16,32))
    source = root/'select'/buyer
    stamp = load(source/'key')
    check(revision()==stamp['files'])
    for g in range(16):
        for k in KINDS:
            check((source/f'{g}-{k}.json').is_file())
    folder = root/f'judge{n}'/buyer
    folder.mkdir(exist_ok=True,parents=True)
    for f in ('prefill/evaluate.py','prefill/judge.py'):
        stamp['files'][f] = digest(Path(f).read_bytes())
    commit_once(folder/'key',canonical(stamp))
    for g in range(16):
        for k in KINDS:
            name = f'{g}-{k}.json'
            dest = folder/name
            if dest.exists():
                continue
            t = now()
            a = load(source/name)[0]
            tape = load(root/'buy'/buyer/name)[0]['tape']
            check(digest(canonical(tape))==a['tape'])
            data,bill = measure(g,k,tape,a['locks'],n)
            bill.update(total=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            commit_once(dest,canonical([data,bill]))
        print(buyer,n,g,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
