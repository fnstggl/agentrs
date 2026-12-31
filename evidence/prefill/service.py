"""Repeated paid prefix service with ordinary cache and a sufficient statistic."""
from collections import Counter
from pathlib import Path
from random import Random
import json
import resource
import sys
import numpy as np
import torch
from work.route import digest,canonical,commit_once
from rollup.practice import now,since
from infix.host import word
from lab.infix import orientation,apply_head
from lab.prefill import check,results
from lab.sparse_writes import empty,dispatch,encode,build
from lab.bindings import fields,unpack
from .select import select,recover,revision
from .screen import load,KINDS
from .host import answers,NEUTRAL
from .inquiry import charges

ARMS = ('recompute','cache','increment','certain','direct','partial','large')
CAP = 4.
LIMIT = 1<<20


def goals(g,n):
    rng = Random(17996350+64*g+n)
    q = []
    for length in (5,7,9,10):
        for _ in range(8):
            a = word(rng.randrange(7),*((rng.randrange(21),rng.randrange(7)) for _ in range(length)))
            b = rng.randrange(21)
            q.append(a+[NEUTRAL[b%7],154+b])
    return q


@torch.no_grad()
def update(net,x,y,counts,previous):
    if counts:
        check(2<=previous<len(x))
        _,_,*items = unpack(x[:2]+x[previous:],y[:2]+y[previous:])
        data = np.frombuffer(counts,dtype='<f8').reshape(2,21,21,7)+fields(*items)
    else:
        _,_,*items = unpack(x,y)
        data = fields(*items)
    a = data/[6,2,1,1,1,6,1]
    a = a.transpose(1,2,0,3).reshape(21,21,14).clip(-3,3).astype('<f4')
    e,law = net(torch.from_numpy(a)[None])
    model = encode(e[0].numpy()>0,law[0].numpy()>0)
    return model,data.astype('<f8').tobytes()


def request(arm,nets,x,y,q,state,save):
    t = now()
    meta,counts = state.split(b'\n',1) if state else (None,b'')
    if meta:
        model,raw,stale,errors = json.loads(meta)
    else:
        model,raw,stale,errors = None,None,0,[0,0]
    work = {}
    direct = dispatch(x,y)
    if arm=='direct':
        chosen = empty(unpack(x,y)[1])
    elif arm=='increment' and direct is None:
        chosen,counts = update(nets['live'],x,y,counts,stale)
    else:
        method = 'live' if arm in ('cache','recompute','increment') else arm
        chosen,r = select(x,y,nets,method,direct)
        if method in ('partial','large'):
            work = dict(r['work'])
            for z in r['source']['strata'].values():
                for key in ('attempts','accepted','unused_slot'):
                    work[key] = work.get(key,0)+z[key]
            work['repairs'] = len(r['replaced'])
    timing = since(t)
    t = now()
    same = model==chosen
    if not same:
        raw,stale,errors = build(chosen).dump(),0,[0,0]
    _,loss = orientation(results(raw,x[stale:]),y[stale:])
    errors = [a+b for a,b in zip(errors,loss)]
    z = apply_head(results(raw,q),errors[1]<errors[0])
    keep = canonical([chosen,raw,len(x),errors])+b'\n'+counts if save and arm!='recompute' else b''
    paid = since(t)
    bill = dict(cpu=timing[0]+paid[0],wall=timing[1]+paid[1],fit=timing,execute=paid,reused=same,
                read=len(state),write=len(keep),graph=len(raw),prefix_start=stale,work=work,
                peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return dict(sha=digest(raw.encode()),errors=errors,answers=z.tolist()),keep,bill


def stream(nets,arm,seq,x,y,tests):
    state = b''
    steps = []
    failed = False
    cost = 0.
    for n in seq:
        rec,state,bill = request(arm,nets,x[:n],y[:n],tests[n],state,n!=seq[-1])
        cost += bill['cpu']
        failed |= cost>CAP or bill['write']>LIMIT or bill['peak']>LIMIT
        steps.append(dict(n=n,rec=rec,bill=bill,miss=failed,cumulative=cost))
    return steps


def run(root):
    folder = root/'service'
    folder.mkdir(exist_ok=True,parents=True)
    t = now()
    nets = recover(root)
    stamp = revision()
    for f in ('prefill/service.py','prefill/service.md'):
        stamp[f] = digest(Path(f).read_bytes())
    commit_once(folder/'key',canonical(stamp))
    if not (folder/'setup').exists():
        commit_once(folder/'setup',canonical(since(t)))
    for g in range(16):
        tests = {n:goals(g,n) for n in (4,8,16,32)}
        for k in KINDS:
            name = f'{g}-{k}.json'
            if (folder/name).exists():
                continue
            tape = load(root/'buy/information'/name)[0]['tape']
            x,y = tape['x'],tape['y']
            rows = {}
            for seq in ((4,8,16,32),(32,)):
                out = rows[str(seq[0])] = {}
                offset = (g+KINDS.index(k))%len(ARMS)
                for arm in ARMS[offset:]+ARMS[:offset]:
                    out[arm] = stream(nets,arm,seq,x,y,tests)
                for i in range(len(seq)):
                    check(out['cache'][i]['rec']==out['increment'][i]['rec']==out['recompute'][i]['rec'])
            t = now()
            labels = {n:answers(g,k,q) for n,q in tests.items()}
            for bucket in rows.values():
                for path in bucket.values():
                    for step in path:
                        n = step['n']
                        step['hits'] = 0 if step['miss'] else sum(a==b for a,b in zip(
                            step['rec']['answers'],labels[n],strict=True))
                        step['prefix'] = digest(canonical([x[:n],y[:n]]))
                        step['inputs'] = digest(canonical(tests[n]))
                        step['charges'] = charges(x[:n])
            commit_once(folder/name,canonical([rows,since(t)]))
        print(g,flush=True)


def report(root):
    d = {}
    for seq in ('4','32'):
        for arm in ARMS:
            c = Counter()
            for g in range(16):
                for k in KINDS:
                    rows = load(root/'service'/f'{g}-{k}.json')[0]
                    for step in rows[seq][arm]:
                        b = step['bill']
                        c[str(step['n'])] += step['hits']
                        c['missed'] += int(step['miss'])
                        for j in ('cpu','wall','reused','read','write','graph'):
                            c[j] += b[j]
                        c['peak'] = max(c['peak'],b['peak'])
                        c['state'] = max(c['state'],b['write'])
            d[seq+'-'+arm] = c
    return dict(results=d,setup=load(root/'service/setup'))


if __name__=='__main__':
    root = Path(sys.argv[1])
    if len(sys.argv)==2:
        run(root)
    else:
        print(canonical(report(root)).decode())
