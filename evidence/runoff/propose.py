"""Grow bounded executable candidates from a measured prefix. No environment calls."""
from copy import deepcopy
import numpy as np
import torch
from lab.graph import check
from lab.runoff import build
from lab.runoff_writer import endpoints,forecast
from work.route import digest,canonical
from .local import polish,decode,cost,encode

WIDTH = 32


def beam(weight,cap,lag):
    """Binding one new pair at a time. Never index a complete topology library."""
    proposals = [(0.,(),list(range(8)))]
    steps = []
    for depth in range(4):
        rows = []
        for s,p,remain in proposals:
            i = remain[0]
            for j in remain[1:]:
                left = [t for t in remain[1:] if t!=j]
                for a,b in [(i,j),(j,i)]:
                    rows.append((s+float(weight[a,b]),p+((a,b),),left))
        proposals = sorted(rows,key=lambda r:-r[0])[:WIDTH]
        steps.append(dict(tested=len(rows),survived=len(proposals),order=digest(canonical(proposals))))
    all_rows = sorted([(s+(law-.5)*lag,p,law) for s,p,_ in proposals for law in (0,1)],
                      key=lambda r:-r[0])
    best = all_rows[:WIDTH]
    scores = [v for v,_,_ in best]
    rows = []
    for _,pairs,law in best:
        links = []
        for i,j in sorted(pairs):
            values = cap[i,j,law]
            # Integer posterior mean under the learned soft capacity distribution.
            a = round(float(values@(np.arange(25)//5)))
            b = round(float(values@(np.arange(25)%5)))
            links.append(1600*law+25*(8*i+j)+5*a+b)
        rows.append(links)
    check(len(set(tuple(v) for v in rows))==WIDTH)
    return np.array(rows),dict(binding=steps,timings=len(all_rows),score=scores,lag=lag)


@torch.no_grad()
def propose(net,x,y,tables):
    check(len(y)==len(x))
    if net is None:
        rng = np.random.default_rng(31709435)
        w = rng.standard_normal((8,8))
        a = rng.standard_normal((8,8,2,25))
        cap = torch.from_numpy(a).softmax(-1).numpy()
        lag = float(rng.standard_normal())
        extra = dict(source='normal')
    else:
        t = torch.tensor([y],dtype=torch.float32)
        out = net(t,endpoints(x),torch.ones_like(t,dtype=torch.bool))
        v,storage,_,l,_ = out
        w,cap,lag = v[0].double().numpy(),storage[0].softmax(-1).double().numpy(),float(l[0])
        extra = dict(state=digest(b''.join(a.numpy().tobytes() for a in out)),
                     estimate=forecast(out,tables)[0].tolist())
    codes,stats = beam(w,cap,lag)
    return codes,dict(stats,**extra,prefix=digest(canonical([x,y])),codes=codes.tolist())


def choose(candidates,table,y):
    edge,base = table
    y = np.asarray(y)
    bill = dict(tested=0)
    after,final = polish(edge,y,candidates,[(i,) for i in range(4)]*3,bill)
    control = cost(base,y)
    initial = cost(edge[candidates].sum(1),y)
    bill['tested'] += len(candidates)+len(control)
    fixed = [['Keep',[],[]],['Local',[],[]]]
    def pick(rows,values):
        r = int(np.argmin(np.r_[control,values]))
        return r,fixed[r] if r<2 else decode(rows[r-2])
    selections = {}
    chosen = dict(first=decode(candidates[0]))
    for name,v,z in [('guard',candidates,initial[:1]),('best',candidates,initial),('tuned',after,final)]:
        selections[name],chosen[name] = pick(v,z)
    result = dict(bill,initial=initial.tolist(),control=control.tolist(),final=final.tolist(),
                  selections=selections,after=after.tolist())
    return chosen,result


def surgery(model):
    cut,sham = deepcopy(model),deepcopy(model)
    if model[2]:
        p,q = cut[2],sham[2]
        check(p==sorted(p))
        p[0][1],p[1][1] = p[1][1],p[0][1]
        q[0],q[1] = q[1],q[0]
    restored = deepcopy(cut)
    if restored[2]:
        p = restored[2]
        p[0][1],p[1][1] = p[1][1],p[0][1]
    check(restored==model)
    return dict(cut=cut,sham=sham,restored=restored)


def edit(tag,net,x,y,tables,table):
    xp,yp = x,y
    if tag=='solo':
        xp,yp = x[:10],y[:10]
    elif tag=='drop8':
        xp,yp = x[:-8],y[:-8]
    elif tag=='repeat':
        xp,yp = x[:16]+(x[10:16]*3)[:16],y[:16]+(y[10:16]*3)[:16]
    candidates,proposal = propose(net,xp,yp,tables)
    result,selection = choose(candidates,table,y)
    if tag=='live':
        for first in ('first','tuned'):
            for k,v in surgery(result[first]).items():
                result[first+'_'+k] = v
    return {tag+'_'+k:v for k,v in result.items()},dict(proposal=proposal,selection=selection)


def freeze(nets,x,y,tables,table):
    records,models = {},{}
    for tag,net in nets.items():
        if tag in ('drop8','repeat') and len(x)!=32:
            continue
        result,records[tag] = edit(tag,net,x,y,tables,table)
        models.update(result)
    sha = {tag:digest(build(*m).dump().encode()) for tag,m in models.items()}
    return dict(records=records,models=models,sha=sha,prefix=digest(canonical([x,y])))
