"""Late revision and anonymous subgraph transport. No keys or scoring interface."""
import json
import numpy as np
from lab.graph import check,Program
from lab.runoff import build
from work.route import digest,canonical
from .propose import propose,choose
from .local import polish,decode,cost,library


def lock(model):
    return dict(model=model,sha=digest(build(*model).dump().encode()))


def select(codes,x,y):
    all_choices,log = choose(np.array(codes),library(x),y)
    return dict(lock(all_choices['tuned']),codes=codes,work=log['tested'],
                choice=log['selections']['tuned'],trace=digest(canonical(log)))


def start(net,table,x,y):
    check(len(x)==len(y)==16)
    codes,stats = propose(net,x,y,table)
    return dict(state=stats['state'],prefix=stats['prefix'],early=select(codes.tolist(),x,y))


def finish(net,table,start,x,y,neutral):
    check(start['prefix']==digest(canonical([x[:16],y[:16]])) and len(x)==len(y)==32)
    check(neutral['x'][:16]==x[:16] and neutral['y'][:16]==y[:16])
    old = start['early']['codes']
    revised,stats = propose(net,x,y,table)
    keep = old[:16]
    chosen = keep+[v for v in revised.tolist() if v not in keep][:16]
    check(len(chosen)==len(set(map(tuple,chosen)))==32)
    # The generator is recomputed on the same prefix for each negative control.
    replay,rec = propose(net,x[:16],y[:16],table)
    check(rec['state']==start['state'] and replay.tolist()==old)
    empty,em = propose(net,neutral['x'][:16],neutral['y'][:16],table)
    check(em['state']==start['state'] and all(all(t%18<2 for t in w) for w in neutral['x'][16:]))
    return dict(revision=select(chosen,x,y),frozen=lock(start['early']['model']),
                rebuild=select(revised.tolist(),x,y),
                replay=select(replay.tolist(),x[:16]*2,y[:16]*2),
                neutral=select(empty.tolist(),neutral['x'],neutral['y']))


def extract(raw):
    # Nodes 0,1,2 are the input, running total and common dry input.
    nodes = json.loads(raw)['nodes']
    end = next(i for i,u in enumerate(nodes) if u[:2]==['combine',1])
    packet = nodes[3:end]
    sources = [r for r in packet if r[:2]==['gather',0]]
    check(len(sources)==2 and len(packet) in (17,19))
    for i,r in enumerate(sources):
        r[2] = dict(slot=i)
    body = canonical(packet)
    check(len(body)<=768)
    return body.ljust(768,b' ')


def metadata(packet):
    ops = json.loads(packet)
    lag = int(len(ops)==19)
    left,right = [max(r[2]) for r in ops if r[0]=='gather' and isinstance(r[2],list)
                  and len(r[2])==23 and r[2][1]==1]
    raw = build(('Direct','Transit')[lag],[left,right]+[4]*6,[[0,1],[2,3],[4,5],[6,7]]).dump()
    check(extract(raw)==packet)
    return lag,left,right


def wrong(packet):
    lag,a,b = metadata(packet)
    cap = [2+(t-1)%5 for t in (a,b)]+[4]*6
    replacement = extract(build(('Direct','Transit')[lag],cap,[[0,1],[2,3],[4,5],[6,7]]).dump())
    check(len(packet)==len(replacement) and packet!=replacement)
    return replacement


def install(model,packet):
    # Place the selected binding first. Fill only the two anonymous input slots.
    k,c,p = model
    if not p or packet is None:
        return build(*model).dump()
    a,b = p[0]
    blank = c.copy()
    blank[a] = blank[b] = 4
    structure = json.loads(build(k,blank,p).dump())
    ops = json.loads(packet)
    for r in ops:
        if r[:2]==['gather',0]:
            j = p[0][r[2]['slot']]
            r[2] = [(t%18)//2 if t//18==j else 0 for t in range(144)]
    structure['nodes'][3:3+len(ops)] = ops
    raw = Program(structure).dump()
    check(raw==build(*model).dump() and extract(raw)==packet)
    return raw


def bind(proposals,x,y,packet):
    # At the common cap each placement has three sweeps. Empty transfer
    # refits all four positions, while the packet is immutable in the others.
    bank,base = library(x)
    y = np.asarray(y)
    values = list(cost(base,y))
    models = [['Keep',[],[]],['Local',[],[]]]
    bill = dict(tested=2)
    for j in range(4):
        order = [j]+[v for v in range(4) if v!=j]
        codes = proposals[:,order].copy()
        if packet is not None:
            lag,a,b = metadata(packet)
            codes = codes%1600+1600*lag
            codes[:,0] = codes[:,0]//25*25+5*(a-2)+b-2
        groups = [(t,) for t in range(int(packet is not None),4)]
        ids,loss = polish(bank,y,codes,groups*3,bill)
        models.extend(decode(r) for r in ids)
        values.extend(loss.tolist())
    selected = int(np.argmin(values))
    raw = install(models[selected],packet)
    return dict(model=models[selected],sha=digest(raw.encode()),active=bool(selected>=2 and packet is not None),
                tested=bill['tested'],which=selected,choices=len(models),score=values[selected],
                assignment=digest(canonical([models,values])),
                sent=len(packet) if packet is not None else 0,fragment=digest(packet) if packet is not None else None)
