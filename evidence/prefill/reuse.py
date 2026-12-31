"""Test a frozen routing fragment with a new role binding and different sign."""
from pathlib import Path
import resource
import sys
import numpy as np
from lab.sparse_writes import build,check
from lab.transmit import extract,rotate,bind
from lab.prefill import results
from lab.infix import orientation,apply_head
from work.route import canonical,commit_once,digest
from rollup.practice import now,since
from .screen import load,BUYERS,KINDS
from .inquiry import Port,charges
from .select import freeze,recover,revision
from .recipient import FAMILIES,interface,port,questions,answers,goals


def transmit(root,b,g,k):
    record = load(root/'select'/b/f'{g}-{k}.json')[0]
    donor = record['locks']['16']['graphs']['live']
    check(freeze(donor['model'])==donor)
    payload = extract(donor['model'])
    wrong = rotate(payload)
    restored = rotate(wrong,13)
    check(payload==restored and len(payload)==14)
    return donor['sha'],dict(intact=payload,wrong=wrong,deleted=bytes(14),absent=None,restored=restored)


def decision(root,net,b,g,k,family):
    t = now()
    donor,messages = transmit(root,b,g,k)
    bill = dict(send=since(t))
    t = now()
    p = Port(port(g,k,family))
    for w in questions(g):
        p.buy(w)
    tape = dict(x=p.x,y=p.y,bill=charges(p.x),events=p.events)
    roles = interface(g)
    bill['acquire'] = since(t)
    arms = {}
    for arm,msg in messages.items():
        t = now()
        model,receipt = bind(net,p.x,p.y,roles,msg)
        arms[arm] = dict(graph=freeze(model),stats=receipt)
        bill[arm] = since(t)
    check(arms['intact']==arms['restored'] and arms['deleted']==arms['absent'])
    return dict(donor=donor,bytes=messages['intact'].hex(),roles=roles,tape=tape,arms=arms),bill


def price(data,g,k,family):
    t = now()
    x,y = data['tape']['x'],data['tape']['y']
    check(answers(g,k,family,x)==y and len(x)==8)
    q = goals(g,family)
    target = np.array(answers(g,k,family,q))
    out = dict(lock=digest(canonical(data)),truth=digest(canonical(target.tolist())),scores={})
    bill = dict(reference=since(t))
    for label,item in data['arms'].items():
        t = now()
        graph = item['graph']
        raw = build(graph['model']).dump()
        check(digest(raw.encode())==graph['sha'])
        rev,cost = orientation(results(raw,x),y)
        z = apply_head(results(raw,q),rev)
        out['scores'][label] = dict(sha=graph['sha'],flag=rev,paid=cost,hits=int((z==target).sum()),
                                    loss=int(np.abs(z-target).sum()),answers=z.tolist())
        bill[label] = since(t)
    s = out['scores']
    check(s['intact']==s['restored'] and s['deleted']==s['absent'])
    return out,bill


def names():
    for b in BUYERS:
        for family in FAMILIES:
            for g in range(16):
                for k in KINDS:
                    yield b,family,g,k,f'{b}-{family}-{g}-{k}.json'


def run(root,phase):
    check(phase in ('reuse','recipient'))
    stamp = revision()
    for f in ('prefill/reuse.md','prefill/reuse.py','lab/transmit.py','prefill/recipient.py'):
        stamp[f] = digest(Path(f).read_bytes())
    folder = root/phase
    folder.mkdir(exist_ok=True,parents=True)
    commit_once(folder/'key',canonical(stamp))
    if phase=='reuse':
        net = recover(root)['live']
    else:
        check(load(root/'reuse/key')==stamp)
        check(all((root/'reuse'/f).is_file() for *_,f in names()))
    for b,family,g,k,f in names():
        if (folder/f).exists():
            continue
        t = now()
        if phase=='reuse':
            data,bill = decision(root,net,b,g,k,family)
        else:
            data,bill = price(load(root/'reuse'/f)[0],g,k,family)
        bill.update(total=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        commit_once(folder/f,canonical([data,bill]))
        if k==KINDS[-1]:
            print(b,family,g,phase,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
