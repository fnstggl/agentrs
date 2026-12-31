"""Open-gate diagnostics using private generator state only in acquisition and grading."""
from itertools import product
from pathlib import Path
from random import Random
import json,time,sys
import numpy as np
from lab.runoff import build,feature,fit,quality,check
from work.route import digest,canonical,commit_once
from .branches import extract,wrong,start,finish,propose,bind
from .writer_panel import ROOT,IX,put
from .credit import writer
from .train import inputs
from .pilot import read
from .host import source,port,detail,charges,goals
from .practice import schedule

HOME = ROOT.parent/'diagnostics'
KINDS = ('Direct','Transit')
RECORDS = [(g,k,s) for g,k,s in product(range(84100,84116),KINDS,(0,1))]+[
           (g,k,m) for g,k,m in product(range(85100,85116),KINDS,('related','misleading'))]


def twin(g,k,s):
    _,c,_,signed = source(g,k)
    rng = Random(1000000+g)
    tested = [set(t//18 for t in w) for w in schedule()[10:]]
    for _ in range(10000):
        a,b,u,v,*other = rng.sample(range(8),8)
        links = [{i,j} for i in (a,b) for j in (u,v)]
        if not any(e in tested[:6] for e in links) and any(e in tested[6:] for e in links):
            c[v] = c[u]
            first = [[a,u],[b,v]] if s==0 else [[a,v],[b,u]]
            return k,c,first+[other[:2],other[2:]],signed
    raise ValueError('twin design')


def recipient(g,k,group):
    _,old,links,original = source(g-2000,k)
    kind = k if group=='related' else KINDS[1-KINDS.index(k)]
    _,c,edges,s = source(g,kind)
    if group=='related':
        i,j = sorted(links)[0]
        a,b = edges[0]
        c[a],c[b] = old[i],old[j]
    return kind,c,edges,-np.copysign(abs(s),original).item()


def measure(ask,x):
    y = [ask(w.copy()) for w in x]
    return dict(x=x,y=y,bill=charges(x))


def acquire(ix):
    g,k,s = ix
    x = schedule()
    if g>=85100:
        return dict(main=measure(port(recipient(*ix),g),x[:12]))
    spec = twin(*ix)
    tape = measure(port(spec,g),x)
    neutral = measure(port(spec,g),x[:16]+[[0]*6]*16)
    return dict(main=tape,neutral=neutral)


def donor(ix):
    g,k,_ = ix
    i = (g-85100)*5+3+KINDS.index(k)
    row = read(ROOT,i,'export',IX[i])['choices']['16']
    model = row['models']['live_tuned']
    raw = build(*model).dump()
    check(digest(raw.encode())==row['sha']['live_tuned'] and model[2]==sorted(model[2]))
    return extract(raw)


def study(net,table,ix,record):
    tape = record['main']
    x,y = tape['x'],tape['y']
    if 'neutral' in record:
        saved = start(net,table,x[:16],y[:16])
        branches = finish(net,table,saved,x,y,record['neutral'])
        return dict(checkpoint=saved,locks=branches)
    packet = donor(ix)
    codes,proposal = propose(net,x,y,table)
    sent = dict(intact=packet,deleted=None,empty=None,wrong=wrong(packet),restored=bytes(bytearray(packet)))
    locks = {t:bind(codes,x,y,v) for t,v in sent.items()}
    check(locks['intact']==locks['restored'] and locks['empty']==locks['deleted'])
    return dict(locks=locks,proposal=proposal,packet=packet.decode().rstrip())


def deploy(ix,record,saved):
    g,k,s = ix
    spec = twin(*ix) if g<85100 else recipient(*ix)
    q = goals(g)
    mean = np.array([detail(spec,w)[1] for w in q])
    def grade(lock,x,y):
        raw = build(*lock['model']).dump()
        check(lock['sha']==digest(raw.encode()))
        z = feature(raw,x+q)
        a = fit(z[:len(x)],y)
        pred = a*z[len(x):]
        return dict(gain=a,score=quality(pred,mean),predictions=digest(canonical(pred.tolist())),
                    counts=digest(canonical(z.tolist())),bytes=len(raw))
    rows = {}
    x,y = record['main']['x'],record['main']['y']
    if g<85100:
        rows['early'] = grade(saved['checkpoint']['early'],x[:16],y[:16])
    for tag,lock in saved['locks'].items():
        if tag=='replay':
            rows[tag] = grade(lock,x[:16]*2,y[:16]*2)
        elif tag=='neutral':
            t = record[tag]
            rows[tag] = grade(lock,t['x'],t['y'])
        else:
            rows[tag] = grade(lock,x,y)
    return dict(rows=rows,truth=digest(canonical(mean.tolist())))


def run(phase):
    HOME.mkdir(exist_ok=True)
    check(phase in ('buy','choose','grade'))
    if phase=='choose':
        net = writer()
        _,_,table = inputs()
    for i,ix in enumerate(RECORDS):
        dest = HOME/f'{i:03}.{phase}'
        if dest.exists():
            read(HOME,i,phase,ix)
            continue
        t,c = time.process_time(),time.monotonic()
        if phase=='buy':
            result = acquire(ix)
        elif phase=='choose':
            result = study(net,table,ix,read(HOME,i,'buy',ix))
        else:
            result = deploy(ix,read(HOME,i,'buy',ix),read(HOME,i,'choose',ix))
        put(dest,ix,result,t,c)
        if i%32==31:
            print(phase,i+1,time.process_time(),flush=True)


if __name__=='__main__':
    run(sys.argv[1])
