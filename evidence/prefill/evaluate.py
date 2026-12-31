"""Deployment-only readout, pending-state intervention and calibration diagnostics."""
import json
from pathlib import Path
import resource
import sys
import numpy as np
from lab.graph import Program,check
from lab.prefill import build,results
from lab.infix import orientation,apply_head
from lab.bindings import unpack
from rollup.practice import now,since
from work.route import digest,canonical,commit_once
from .screen import load,links,measure,BUYERS,KINDS
from .effects import recover,revision,forecast
from .host import reference,answers,goals


def surgery(raw):
    original = Program.load(raw).dump()
    check(raw==original)
    patched = {}
    for name,slope in (('cut',0),('sham',1)):
        obj = json.loads(raw)
        ops = obj['nodes']
        old = len(ops)
        for idx,node in enumerate(ops[:old]):
            if node[0]=='write' and node[1]>0:
                ops[idx] = ['affine',node[2],slope,0]
                ops.append(['write',node[1],idx])
        patched[name] = Program(obj).dump()
    obj = json.loads(patched['cut'])
    ops = obj['nodes']
    check(len(ops)-old==len(obj['initial'])-1)
    for _,c,j in ops[old:]:
        check(ops[j][0]=='affine' and ops[j][2:]==[0,0])
        ops[j] = ['write',c,ops[j][1]]
    obj['nodes'] = ops[:old]
    patched['restore'] = Program(obj).dump()
    check(patched['restore']==raw)
    return patched


def contrasts(x,y,z):
    j = np.asarray([w[-1] for w in x[2:]])
    y,z = np.asarray(y[2:]),np.asarray(z[2:])
    correct = z==y
    pairs = np.triu((j[:,None]==j)&(y[:,None]!=y),1)
    return [int(pairs.sum()),int((pairs&(z[:,None]!=z)).sum()),
            int((pairs&correct[:,None]&correct).sum())]


def intervene(graph,saved,x,y,q,target):
    raw = build(graph['model']).dump()
    check(digest(raw.encode())==graph['sha']==saved['sha'])
    blank = build(['flat',graph['model'][1],[],[]]).dump()
    data = {}
    for label,changed in surgery(raw).items():
        paid,test = results(changed,x),results(changed,q)
        flag,cost = orientation(paid,y)
        z = apply_head(test,flag)
        pair = contrasts(x,y,apply_head(paid,flag))
        if label=='cut':
            check(pair[1:]==[0,0] and np.array_equal(paid,results(blank,x)))
            check(np.array_equal(test,results(blank,q)))
        else:
            check(z.tolist()==saved['answers'] and cost==saved['paid'] and flag==saved['flag'])
            check(np.array_equal(paid,results(raw,x)))
        data[label] = dict(sha=digest(changed.encode()),size=len(changed),nodes=len(Program.load(changed).ops),
                           flag=flag,paid=cost,hits=int((z==target).sum()),answers=z.tolist(),pairs=pair)
    return data


def calibrate(nets,x,y,lock,expected):
    _,_,writers,_,read,mask,_ = unpack(x,y)
    seen = np.zeros((21,21),dtype=bool)
    seen[writers[mask],np.broadcast_to(read[:,None],mask.shape)[mask]] = True
    links_true = links(expected)
    other = np.triu(np.ones_like(seen),1)
    readers = np.equal.outer(expected[3],expected[3]) if expected[0]!='flat' else np.zeros_like(seen)
    data = {}
    for arm,net in nets.items():
        prediction,sha = forecast(net,x,y)
        check(sha==lock['forecast'][arm])
        link,pair = prediction[0]
        link = 1/(1+6*np.exp(-link))
        pair = 1/(1+9*np.exp(-pair))
        def score(a,b,m):
            return [int(m.sum()),int(b[m].sum()),float(a[m].sum()),float(np.square(a[m]-b[m]).sum())]
        data[arm] = dict(seen=score(link,links_true,seen),missing=score(link,links_true,~seen),
                         shared=score(pair,readers,other))
    return data


def run(root,buyer,n):
    check(buyer in BUYERS and n in (16,32))
    nets = recover(root)
    source = root/'effects'/buyer
    stamp = revision(nets)
    check(load(source/'key')==stamp)
    for g in range(16):
        for k in KINDS:
            check((source/f'{g}-{k}.json').is_file())
    folder = root/f'eval{n}'/buyer
    folder.mkdir(exist_ok=True,parents=True)
    stamp['files']['prefill/evaluate.py'] = digest(Path('prefill/evaluate.py').read_bytes())
    commit_once(folder/'key',canonical(stamp))
    for g in range(16):
        for k in KINDS:
            name = f'{g}-{k}.json'
            dest = folder/name
            if dest.exists():
                continue
            start = now()
            record = load(source/name)[0]
            tape = load(root/'buy'/buyer/name)[0]['tape']
            check(record['tape']==digest(canonical(tape)))
            locks = record['locks']
            data,bill = measure(g,k,tape,locks,n)
            t = now()
            x,y = tape['x'][:n],tape['y'][:n]
            q = goals(g)
            truth = np.array(answers(g,k,q))
            data['surgery'] = {}
            for m,lock in locks.items():
                if int(m)<=n:
                    data['surgery'][m] = intervene(lock['graphs']['live'],data['scores']['live-'+m],
                                                   x,y,q,truth)
            bill['surgery'] = since(t)
            t = now()
            data['calibration'] = calibrate(nets,x,y,locks[str(n)],reference(g,k)[0])
            bill.update(calibration=since(t),total=since(start),
                        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            commit_once(dest,canonical([data,bill]))
        print(buyer,n,g,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
