"""Freeze each practice history separately. No D09 holdout enters training."""
import gzip
import json
import sys
import torch
from .records import CACHE,ROOT,measure,pack,commit_once,digest,canonical,require
from .network import Preference,counts,tests,losses,load,encode

VARIANTS = ('start','short','trained','shuffle')


def ready():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def inputs(h):
    lock = json.loads(gzip.decompress((ROOT/'practice.json.gz').read_bytes()))
    rows = []
    for i in range(1064):
        item = json.loads((CACHE/'practice'/str(h)/f'{i}.json').read_bytes())
        require((item['h'],item['i'])==(h,i),'example')
        rows.append(item['paid'])
    for j,block in enumerate([rows[:1000],rows[1000:]]):
        require(digest(canonical(block))==lock[2*h+j]['sha'],'practice lock')
    x,y = zip(*rows)
    a = torch.stack([counts([w[:n] for w in x],[w[:n] for w in y],13) for n in (4,8,12,16)])
    b,c,d = tests(x,y)
    return (a[:,:1000],b[:1000],c[:1000],d[:1000]),(a[-1,1000:],b[1000:],c[1000:],d[1000:])


def optimize(model,data,h,n,shuffle):
    optimizer = torch.optim.Adam(model.parameters(),lr=.004)
    rng = torch.Generator().manual_seed(841000+h)
    assignment = (torch.randperm(n,generator=torch.Generator().manual_seed(851000+h))
                  if shuffle else torch.arange(n))
    obs,pair,reply,clock = data
    logs = []
    for epoch in range(12):
        idx = torch.randperm(n,generator=rng)
        block = (torch.full((n,),3) if epoch%2 else torch.randint(0,4,(n,),generator=rng))
        stats = torch.zeros(3)
        steps = 0
        for ids in idx.split(32):
            optimizer.zero_grad(set_to_none=True)
            j = assignment[ids]
            edge,mode = losses(model,obs[block[ids],ids],pair[j],reply[j],clock[j])
            (edge+.20*mode).backward()
            size = torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            stats += len(ids)*torch.stack((edge.detach(),mode.detach(),size))
            optimizer.step()
            steps += 1
        logs.append(dict(epoch=epoch,steps=steps,prefixes=4*(int(block.sum())+n),
                         order=digest(canonical([idx.tolist(),block.tolist()])),means=(stats/n).tolist()))
    return dict(epochs=logs,shuffle=digest(canonical(assignment.tolist())))


def evaluate(model,validation):
    x,pair,reply,clock = validation
    with torch.no_grad():
        a,b = losses(model,*validation)
        edge,mode = model(x)
        return dict(edge=float(a),mode=float(b),joint=float(a+.2*b),
                    raw=digest(edge.numpy().tobytes()+mode.numpy().tobytes()),
                    tested=edge[torch.arange(len(x))[:,None],pair[:,:,0],pair[:,:,1]].tolist(),
                    route=mode.tolist())


def run(h,variant,data,validation):
    torch.manual_seed(824000+h)
    model,init = measure(Preference)
    n = {'start':0,'short':100,'trained':1000,'shuffle':1000}[variant]
    work,cost = measure(lambda:optimize(model,data,h,n,variant=='shuffle') if n else {})
    state = encode(model)
    raw = canonical(state)
    score,judge = measure(lambda:evaluate(load(json.loads(raw)),validation))
    return dict(h=h,variant=variant,n=n,init=init,work=work,cost=cost,score=score,judge=judge,
                theta=state,bytes=len(raw),sha=digest(raw))


def fit(h):
    directory = CACHE/'theta'/str(h)
    directory.mkdir(parents=True,exist_ok=True)
    if all((directory/(v+'.json')).exists() for v in VARIANTS):
        return
    (data,val),cost = measure(inputs,h)
    commit_once(directory/f'prep-{len(list(directory.glob("prep-*.json")))}.json',canonical(cost))
    for name in VARIANTS:
        p = directory/(name+'.json')
        if not p.exists():
            rec = run(h,name,data,val)
            commit_once(p,canonical(rec))
            print(h,name,'nats',round(rec['score']['joint'],5),'cpu',round(rec['cost']['cpu'],2),
                  'kib',rec['cost']['kib'],flush=True)


def collect():
    rows = []
    for h in range(8):
        folder = CACHE/'theta'/str(h)
        prep = [json.loads(p.read_bytes()) for p in sorted(folder.glob('prep-*.json'))]
        models = [json.loads((folder/(name+'.json')).read_bytes()) for name in VARIANTS]
        for v,item in zip(VARIANTS,models):
            require(item['variant']==v and item['h']==h,'membership')
            require(item['sha']==digest(canonical(item['theta'])),'changed tensors')
        require([r['order'] for r in models[2]['work']['epochs']]==
                [r['order'] for r in models[3]['work']['epochs']],'unmatched batches')
        rows.append(dict(h=h,prep=prep,models=models))
    commit_once(ROOT/'theta.json.gz',pack(rows))


if __name__=='__main__':
    ready()
    for h in map(int,sys.argv[1:]):
        fit(h)
    if len(sys.argv)==1:
        collect()
