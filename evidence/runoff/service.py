"""Single-thread post-acquisition requests and an explicit learned-state deletion."""
from pathlib import Path
import json,sys,time,resource
from math import sqrt,log
import numpy as np
import torch
from torch import nn
from lab.runoff import build,feature,fit,check
from work.route import digest,canonical,commit_once
from .credit import writer,ROOT
from .local import library
from .train import inputs
from .pilot import read
from .writer_panel import IX
from .propose import propose,choose

MODES = ('hidden','memo','deleted','append','scratch')
HOME = ROOT/'service'


class Cache(nn.Module):
    def __init__(self,layer,mode):
        super().__init__()
        self.layer = layer
        self.mode = mode
        self.kept = self.previous = None
        self.pending = []
        self.work = 0

    def forward(self,x):
        if self.kept is None:
            self.kept = self.layer(x)
            self.work += 64
        elif self.mode=='hidden':
            # Only the two directions of each newly observed pair can change.
            changed = set()
            for w in self.pending:
                a,b = (s//18 for s in w[:2])
                changed.update(((a,b),(b,a)))
            i,j = zip(*sorted(changed))
            new = self.layer(x[0,i,j])
            self.kept[0,i,j] = new
            self.work += len(changed)
        else:
            # A generic functional cache can detect unchanged rows by equality.
            modified = (x!=self.previous).any(-1)
            cached = self.layer(x[modified])
            self.kept[modified] = cached
            self.work += len(cached)
        if self.mode=='memo':
            self.previous = x.clone()
        return self.kept


@torch.no_grad()
def service(net,spec,tables,tape,mode,steps):
    t0,t1 = time.process_time(),time.monotonic()
    layer = net.start
    reuse = mode in ('hidden','memo')
    if reuse:
        cache = Cache(layer,mode)
        net.start = cache
    try:
        previous = 0
        memory = 0
        built = 0
        if mode in ('hidden','memo','deleted'):
            bank = library(spec['x'])
            built += len(spec['x'])
            ids = {tuple(w):i for i,w in enumerate(spec['x'])}
            memory = sum(a.nbytes for a in bank)
        answers = []
        for n in steps:
            x,y = tape['x'][:n],tape['y'][:n]
            if mode=='scratch':
                table = library(x)
                built += n
            elif mode=='append':
                update = library(x[previous:])
                table = tuple(np.hstack([a,b]) for a,b in zip(table,update)) if previous else update
                built += n-previous
                memory = sum(a.nbytes for a in table)
            else:
                idx = [ids[tuple(w)] for w in x]
                table = tuple(np.ascontiguousarray(a[:,idx]) for a in bank)
            if reuse:
                cache.pending = x[previous:]
            codes,history = propose(net,x,y,tables)
            variants,selection = choose(codes,table,y)
            model = variants['tuned']
            raw = build(*model).dump()
            z = feature(raw,x)
            g = fit(z,y)
            payload = canonical(dict(raw=raw,gain=g))
            answers.append(dict(sha=digest(raw.encode()),head=g,export=digest(payload),bytes=len(payload),
                                first=history['codes'][0],tested=selection['tested'],
                                expansions=sum(v['tested'] for v in history['binding'])+history['timings'],
                                cpu=time.process_time()-t0))
            previous = n
        if reuse:
            memory += sum(z.nbytes for z in (cache.kept,cache.previous) if z is not None)
        work = cache.work if reuse else 64*len(steps)
    finally:
        if reuse:
            net.start = layer
    cpu = time.process_time()-t0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(answers=answers,cpu=cpu,wall=time.monotonic()-t1,peak=peak,embeddings=work,
                stored_arrays=memory,columns=built,miss=bool(cpu>3 or peak>1024**2))


def run():
    HOME.mkdir(exist_ok=True)
    start,clock = time.process_time(),time.monotonic()
    net = writer()
    spec,_,tables = inputs()
    init = dict(cpu=time.process_time()-start,wall=time.monotonic()-clock,shared_table_bytes=tables.nbytes,
                parameters=sum(p.nbytes for p in net.parameters()))
    if not (HOME/'init').exists():
        commit_once(HOME/'init',canonical(init))
    rows = []
    for i,(g,k,_) in enumerate(IX):
        ix = (g,k,'delayed')
        dest = HOME/f'{i:03}'
        if not dest.exists():
            tape = read(ROOT/'buyers',i,'paid',ix)
            record = {}
            order = MODES[i%5:]+MODES[:i%5]
            for label,steps in [('stream',[10,12,16,24,32]),('final',[32])]:
                record[label] = {a:service(net,spec,tables,tape,a,steps) for a in order}
            commit_once(dest,canonical(dict(ix=ix,order=order,bill=tape['bill'],results=record)))
        row = json.loads(dest.read_bytes())
        check(row['ix']==list(ix))
        rows.append(row)
        if i%20==19:
            print(i+1,time.process_time(),flush=True)
    return dict(shared=json.loads((HOME/'init').read_bytes()),units=rows)


def report(data):
    rows = data['units']
    ret = {}
    for kind in ('stream','final'):
        summary = {}
        ref = np.array([v['results'][kind]['hidden']['cpu'] for v in rows]).clip(0,3)
        for mode in MODES:
            cases = [r['results'][kind][mode] for r in rows]
            times = np.array([a['cpu'] for a in cases]).clip(0,3)
            mismatch = sum(p['export']!=q['export'] for r,a in zip(rows,cases)
                          for p,q in zip(r['results'][kind]['deleted']['answers'],a['answers'],strict=True))
            published = 0
            for i,(row,case) in enumerate(zip(rows,cases)):
                saved = read(ROOT/'buyers',i,'score',row['ix'])['steps']
                for n,j in ([(16,2),(32,-1)] if kind=='stream' else [(32,-1)]):
                    expected = saved[str(n)]['live_tuned']
                    actual = case['answers'][j]
                    published += int(expected['sha']!=actual['sha'] or
                                     expected['fits'][str(n)]['gain']!=actual['head'])
            delta = (.9*times-ref).reshape(16,5).mean(1)
            summary[mode] = dict(mismatch=mismatch,published=published,seconds=float(times.sum()),
                                 failures=sum(v['miss'] for v in cases),
                                 peak=max(v['peak'] for v in cases),
                                 columns=sum(v['columns'] for v in cases),
                                 embeddings=sum(v['embeddings'] for v in cases),
                                 storage=max(v['stored_arrays'] for v in cases),
                                 difference=delta.tolist(),mean=float(delta.mean()))
        ret[kind] = summary
    ret['radius'] = 5.7*sqrt(log(2*8/.05)/32)
    return ret


if __name__=='__main__':
    data = run()
    data['report'] = report(data)
    print(data['shared'])
    for s in ('stream','final'):
        for k,v in data['report'][s].items():
            print(s,k,{t:l for t,l in v.items() if t!='difference'})
    if len(sys.argv)>1:
        commit_once(Path(sys.argv[1]),canonical(data)+b'\n')
