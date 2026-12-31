"""Independent held-practice checks. Use existing records only. No goal orders."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys

import torch

if __package__:
    from . import practice_read as rd, train_read as tr, footprint
else:
    import practice_read as rd, train_read as tr, footprint

SETTINGS = [(16,3,.002,10),(16,3,.002,1),(8,3,.002,10),(32,3,.002,10),
            (16,1,.002,10),(16,3,.0005,10),(16,3,.008,10)]


def f32(arrays):
    return tuple(torch.tensor(a,dtype=torch.float32) for a in arrays[:2])


def panel(folder,root):
    archive = json.loads(gzip.decompress((folder/'adequacy.json.gz').read_bytes()))
    rows = [rd.records(folder,tag) for tag in rd.LABELS]
    info = archive['held']
    for tag in ('get','gradcost','tinycost'):
        rd.cost(archive[tag])
    receipt,bill,scale,gap = rd.verify(root,520,0,True,
        None if root is not None else dict(experience=info,block=0))
    rd.check(receipt==info,'held practice tape')
    for condition in rows:
        for run in condition:
            for rec in run['records']:
                rd.check(all(rec['experience'][k]!=info[k] for k in ('orders','replies','inputs','future')),
                         'matched a complete training block')
    x,y = f32(rd.reconstruct(info,520,0))
    # The hypothetical scrambled overlap of the held panel has no evaluation role.
    del bill['scramble_overlap']
    summary = dict(group=520,block=0,records=rd.digest(rd.raw(info)),counts=bill,scales=scale.tolist(),
                   closest_zero=round(gap,14))
    return archive,rows,(x,y),summary


def gradient(x,y,reference):
    x,y = x[:3].double(),y[:3].double()
    params = [v.detach().double().requires_grad_() for v in tr.tensors(0)]
    def loss():
        return tr.objective(tr.forward(params,x),y)
    grad = torch.autograd.grad(loss(),params)
    rd.check(len(reference)==3,'gradient coverage')
    residual = []
    with torch.no_grad():
        for layer,ref in zip((0,2,4),reference):
            slot = int(grad[layer].abs().argmax())
            adjoint = grad[layer].flatten()[slot].item()
            vector = params[layer].flatten()
            z = vector[slot].item()
            h = 1.e-5
            vector[slot] = z+h
            hi = loss().item()
            vector[slot] = z-h
            lo = loss().item()
            vector[slot] = z
            numerical = (hi-lo)/(2*h)
            rd.check(ref==dict(index=slot,gradient=adjoint,numerical=numerical),'double adjoint')
            rd.check(abs(adjoint)>1.e-7 and abs(adjoint-numerical)<1.e-6,'gradient discrepancy')
            residual.append(abs(adjoint-numerical))
    return max(residual)


def setup(width):
    w = tr.tensors(0,width)
    return w,[torch.zeros_like(q) for q in w],[torch.zeros_like(q) for q in w]


def public(archive,runs,held):
    training = [f32(rd.reconstruct(rec['experience'],0,i))
                for i,rec in enumerate(runs[0][0]['records'][:10])]
    error = gradient(*training[0],archive['gradient'])
    state = setup(32)
    tiny = archive['tiny']
    x,y = (t[:4] for t in training[0])
    rd.check(tr.grade(state[0],x,y)==tiny['start'] and tiny['updates']==240,'tiny data')
    augmented = tuple(torch.cat((t,-t)) for t in (x,y))
    for t in range(1,241):
        tr.update(*state,t,*augmented,lr=.006)
    rd.check(tr.grade(state[0],x,y)==tiny['end'],'tiny outcome')
    scores = []
    rd.check(len(archive['comparisons'])==len(SETTINGS),'parameter grid')
    for case,(width,steps,lr,size) in zip(archive['comparisons'],SETTINGS):
        rd.cost(case['cost'])
        rd.check((case['width'],case['steps'],case['lr'],case['investigations'],case['updates'])==
                 (width,steps,lr,size*100,100),'practice control')
        state = setup(width)
        for i in range(10):
            x,y = training[i%size]
            generator = rd.rng(931057,0,i)
            for epoch in range(2):
                order = generator.permutation(100)
                for j in range(5):
                    subset = order[20*j:20*j+20]
                    tr.update(*state,10*i+5*epoch+j+1,x[subset],y[subset],steps,lr)
        result = tr.grade(state[0],*held,steps)
        rd.check(case['result']==result,('comparison outcome',width,steps,lr,size))
        scores.append(dict(settings=[width,steps,lr,size],hits=result['hits'],ce=result['ce']))
    rd.check(archive['comparisons'][0]['result']==archive['series'][2]['result'] and
             tr.commitment(tr.tensors(0))==archive['series'][0]['hash'],'control locks')
    return dict(max_gradient_error=error,tiny_hits=[tiny[k]['hits'] for k in ('start','end')],
                tiny_sites=tiny['end']['size'],comparisons=scores)


def series(archive,runs,held,root):
    phases = [('live',n) for n in tr.LEVELS]+[('scramble',1000)]
    records = archive['series']
    groups = [(g,k,n) for g in range(8) for k,n in phases]
    rd.check([(r['group'],r['kind'],r['n']) for r in records]==groups,'held series coverage')
    results = defaultdict(list)
    blind = torch.from_numpy(footprint.blind(held[0].numpy(),3))
    for row,(g,tag,n) in zip(records,groups):
        rd.cost(row['cost'])
        rd.cost(row['load'])
        w = tr.saved(root/f'{tag}-{g}',n)
        rd.check(tr.commitment(w)==runs[rd.LABELS.index(tag)][g]['hashes'][str(n)]==row['hash'],
                 'held series weights')
        metric = tr.grade(w,*held,blind=blind)
        rd.check(metric==row['result'],('held series',g,tag,n))
        results[f'{tag}-{n}'].append(metric)
    summary = {}
    for k,group in results.items():
        summary[k] = dict(hits=[r['hits'] for r in group],
                          mean_ce=sum(r['ce'] for r in group)/8,
                          raw=rd.digest(rd.raw(group)))
    return dict(verified=len(records),forced_ties=int((blind & (held[1]!=0)).sum()),series=summary)


if __name__=='__main__':
    mode = sys.argv[1]
    rd.check(mode in ('public','series'),'mode')
    root = Path(sys.argv[2]) if len(sys.argv)>2 else rd.ROOT
    torch.set_num_threads(1)
    archive,runs,held,receipt = panel(Path('survey'),root if mode=='series' else None)
    result = public(archive,runs,held) if mode=='public' else series(archive,runs,held,root)
    print(rd.raw(dict(panel=receipt,checks=result)).decode())
