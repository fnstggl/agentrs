"""Independent reconstruction of paired proposals and strict paid decisions."""
from collections import Counter
from itertools import combinations,product
import numpy as np
import torch
from torch.nn import functional as F
from lab.joint_credit import describe
from intervals.review import interval_check as v,slates as sl,pilot_check as pilot

check,equal,sha=v.check,v.equal,v.sha
SNAPS=dict(live0=('live',0),live100=('live',5),live1000=('live',50),live10000=('live',500),
           shuffled=('shuffled',500),blind=('blind',500),separate=('separate',500))
LIMITED=(*SNAPS,'random','marginal','additive')
ARMS=('parent','single',*LIMITED,'full')
SITES=tuple(combinations(range(4),2))
OPTS=16
FULL=256
TERM_INDEX={sha(t):i for i,t in enumerate(sl.LANGUAGE)}
EXTRA=('intervals/paired.py','intervals/learn.py','lab/joint_credit.py','lab/paired_edits.py',
       'intervals/credit.md','intervals/joint.md','aggregate/train.py','rollup/practice.py')


def checkpoints(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ids={}
    models={}
    for name,(mode,n) in SNAPS.items():
        d=root/('joint-'+mode)
        lock=v.read(d/'lock')
        equal(lock['mode'],mode,'training mode')
        for file,h in lock['files'].items():
            check(sha((v.ROOT/file).read_bytes())==h,'training source')
        net=torch.load(d/f'{n}.pt',map_location='cpu',weights_only=True)
        layers=[tuple(net[f'layers.{i}.{k}'] for k in ('weight','bias')) for i in (0,2,4)]
        key=sha(b''.join(a.numpy().astype('<f4').tobytes() for pair in layers for a in pair))
        if n:
            equal(key,v.read(d/'steps.json')[n-1]['key'],'learned checkpoints')
        else:
            torch.manual_seed(15096350)
            for (w,b),a,c in zip(layers,(83,64,32),(64,32,1),strict=True):
                layer=torch.nn.Linear(a,c)
                check(torch.equal(w,layer.weight) and torch.equal(b,layer.bias),'initial weights')
        models[name]=layers
        ids[name]=key
    return models,ids


def source(root,d,ids):
    key=v.read(root/'fit'/d/'key')
    equal(sha(key),pilot.LOCK,'pilot source')
    spec=dict(files={f:sha((v.ROOT/f).read_bytes()) for f in (*key,*EXTRA)},models=ids)
    for phase in ('pick','replay','grade16','grade32'):
        equal(v.read(root/'paired'/phase/d/'key'),spec,'proposal or grade source')
    return sha(spec)


@torch.no_grad()
def score(name,model,features):
    def net(x):
        for w,b in model[:-1]:
            x=F.silu(F.linear(x,w,b))
        return F.linear(x,*model[-1]).flatten()
    z=torch.from_numpy(features)
    if name=='blind':
        z=z.clone()
        z[:,14:32]=0
        z[:,46:]=0
    if name=='separate':
        a,b=torch.zeros_like(z),torch.zeros_like(z)
        a[:,:32]=z[:,:32]
        b[:,32:64]=z[:,32:64]
        return (net(a)+net(b)).numpy()
    return net(z).numpy()


def shortlist(ordered,signals,present,rng):
    # Stable loss ordering, then retain the first instance of each new signal.
    unique={}
    old=signals[present].tobytes()
    for i in ordered:
        key=signals[i].tobytes()
        if key!=old:unique.setdefault(key,int(i))
    queue=list(unique.values())
    check(len(queue)>=OPTS,'too few alternatives')
    ids=queue[:12]+[queue[12+j] for j in rng.choice(len(queue)-12,4,replace=False)]
    return rng.permutation(ids).tolist(),len(queue)


def predictions(parent,j,ids,x):
    result=[]
    for k in ids:
        trial=parent.copy()
        trial[j]=k
        result.append(v.totals(sl.decode(trial),x))
    return np.stack(result)


def top(logits):
    check(logits.shape==(FULL,) and np.isfinite(logits).all(),'score vector')
    selected=sorted(range(FULL),key=lambda j:(-float(logits[j]),j))[:8]
    return dict(order=selected,scores=logits[selected].tolist(),digest=sha(logits.astype('<f4').tobytes()))


def ranks(signals,x,y,parent,ids,costs,nets):
    # Only single executions and prefix information enter this computation.
    rng=np.random.default_rng(15296350)
    previous=v.totals(sl.decode(parent),x)
    terms=[predictions(parent,j,choices,x) for j,choices in enumerate(ids)]
    forecasts=[]
    for a,b in SITES:
        marginal=np.add.outer(costs[a][ids[a]].min(1),costs[b][ids[b]].min(1)).ravel()
        pred=terms[a][:,None]+terms[b][None,:]-previous
        additive=np.minimum(abs(pred-y).sum((2,3)),abs(pred+y).sum((2,3))).ravel()
        features,m,u=describe(signals,y,parent,(a,b),(np.array(ids[a]),np.array(ids[b])))
        check(np.array_equal(marginal,m) and np.array_equal(additive,u),'single-only summaries')
        logits={k:score(k,net,features) for k,net in nets.items()}
        logits.update(random=rng.permutation(FULL),marginal=-marginal,additive=-additive)
        offered={k:top(z) for k,z in logits.items()}
        forecasts.append(dict(arms=offered,sites=[a,b],features=sha(features.astype('<f4').tobytes())))
    return forecasts


def cartesian(p,ids):
    rows=[]
    for a,b in SITES:
        for i,j in product(ids[a],ids[b]):
            row=p.copy()
            row[a],row[b]=i,j
            rows.append(row)
    return rows


def joint_result(costs,rows,bank,baseline,fallback,indices):
    # Always visit in global site-pair and row-major order for the cost tie.
    ix=sorted(indices)
    local=costs[ix]
    reduced=local.min(1)
    offer=int(reduced.min())
    j=ix[reduced.tolist().index(offer)]
    pair,cell=divmod(j,FULL)
    detail=dict(baseline,first=[pair,cell],offer=offer,both=costs[j].tolist(),evaluated=len(ix),
                errors=sl.fingerprint(local))
    winner=fallback
    if offer<baseline['paid']:
        winner=rows[j]
        alone=[int(bank[t][winner[t]].min()) for t in SITES[pair]]
        detail.update(kind='joint',paid=offer,singles=alone)
    return detail,winner,int((reduced==offer).sum())


def reconstruct(x,y,source,nets,graphs):
    prefix=sha([x.tolist(),y.tolist()])
    equal(prefix,source['prefix'],'parent tape')
    signals=sl.terms(x)
    proposals,original=sl.solve(signals,y,x)
    equal(original,source['local'],'local trajectory')
    parent=proposals['local']
    graph=graphs(parent)
    equal(graph,source['graphs']['local'],'parent graph')
    loss=original['best_paid']
    result=dict(parent=graph,loss=loss,prefix=prefix)
    base=dict(kind='keep',paid=loss)
    stats=Counter(prefixes=1)
    if not loss or type(parent) is int:
        why='fit' if not loss else 'raw'
        stats.update([why])
        result.update(skip=why,graphs={a:graph for a in ARMS},actions={a:base for a in ARMS})
        return result,stats
    p=[*(TERM_INDEX[sha(t)] for t in parent[:4]),*parent[4:]]
    m=np.ascontiguousarray(signals.transpose(2,0,1))
    banks=[sl.replacements(m,y.astype(np.int16),p,j) for j in range(4)]
    rng=np.random.default_rng(15196350)
    ids,notes=[],[]
    for j,c in enumerate(banks):
        order=sorted(range(len(c)),key=c.min(1).tolist().__getitem__)
        take,distinct=shortlist(order,signals,p[j],rng)
        ids.append(take)
        item=order[0]
        notes.append(dict(single=item,loss=int(c[item].min()),unique=distinct,costs=sl.fingerprint(c)))
        check(int(c[p[j]].min())==loss,'incumbent price')
    site=min(range(4),key=lambda j:notes[j]['loss'])
    best=notes[site]['loss']
    single=p.copy()
    if best<loss:single[site]=notes[site]['single']
    action=dict(parent=base,single=dict(kind='single' if best<loss else 'keep',paid=best))
    plans=ranks(signals,x,y,p,ids,banks,nets)
    record=dict(p=p,ids=ids,notes=notes,pairs=plans)
    result.update(record=record,lock=sha(record))
    stats.update(eligible=1,single_prices=sum(map(len,banks)),pairs=len(plans),choice_slots=6*256,
                 scored=len(LIMITED)*6*256,selected=len(LIMITED)*6*8)
    rows=cartesian(p,ids)
    costs=sl.price(m,y.astype(np.int16),rows)
    result['opportunities']=(costs.min(1).reshape(6,256)<best).sum(1).tolist()
    stats.update(opportunities=sum(result['opportunities']),full_prices=len(rows),
                 sign_ties=int(np.sum(costs[:,0]==costs[:,1])))
    winners={'parent':p,'single':single}
    for arm in (*LIMITED,'full'):
        ix=range(len(rows)) if arm=='full' else [
            index+FULL*j for j,slate in enumerate(plans) for index in slate['arms'][arm]['order']]
        move,winner,ties=joint_result(costs,rows,banks,action['single'],single,ix)
        action[arm]=move
        winners[arm]=winner
        stats.update(best_cost_ties=int(ties>1),fallback_equal=int(move['offer']==best))
    result.update(actions=action,graphs={a:graphs(sl.decode(t)) for a,t in winners.items()})
    return result,stats
