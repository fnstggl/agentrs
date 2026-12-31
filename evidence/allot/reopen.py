"""Branch from one serialized rule-specific Gaussian state after the same 16 orders."""
from io import BytesIO
import numpy as np
import torch
from .collect import read,measure,CACHE,archive
from .evidence import encode,signs,rules
from .ep_learn import restore
from .sites import guard,infer,materialize
from work.route import canonical,digest,require,commit_once


def same_inputs(arm,late,neutral,twin):
    x,y = late['x'],late['y']
    if arm=='neutral':
        return neutral['x'],neutral['y']
    if arm in ('early','frozen'):
        return x[:16],y[:16]
    if arm=='suppress':
        return x[:24],y[:24]
    if arm=='repeat':
        return x[:16]*2,y[:16]*2
    if arm=='exchange':
        require(x==twin['x'],'actions')
        return x,y[:24]+twin['y'][24:]
    return x,y


def solve(x,y,net,steps,source=None,duplicate=False,save=False):
    if duplicate:
        require(x[:16]==x[16:] and y[:16]==y[16:],'duplicated purchase')
        ids,p,record = encode(x[:16],y[:16],rules())
        ids,p = np.tile(ids,(2,1)),np.tile(p,(1,2,1))
        record['mass'] = [2*u for u in record['mass']]
    else:
        ids,p,record = encode(x,y,rules())
    z = torch.from_numpy(signs(ids))[None]
    if source:
        with np.load(BytesIO(source),allow_pickle=False) as snapshot:
            initial = [[torch.from_numpy(snapshot[f'{j}{h}']) for h in range(2)] for j in range(2)]
    else:
        initial = [None,None]
    selected = int(np.argmax(record['mass']))
    values,profiles,state = [],[],{}
    for j in range(2):
        w,info,_,stage = infer(net,z,torch.from_numpy(p[j])[None],steps,True,initial[j])
        for h,array in enumerate(stage):
            state[f'{j}{h}'] = array.numpy()
        profiles.append(info)
        values.append(w)
    base,_ = guard(x,y)
    m = base or dict(kind='induced',v=values[selected],rule=rules()[selected],edit='none')
    materialize({'selected':m})
    raw = None
    if save:
        buffer = BytesIO()
        np.savez(buffer,**state)
        raw = buffer.getvalue()
        folder = CACHE/'snapshots'
        folder.mkdir(exist_ok=True)
        commit_once(folder/digest(raw),raw)
    return dict(model=m,profiles=profiles,choice=selected,info=record,
                evidence=digest(canonical([x,y])),parent=None if source is None else digest(source)),raw


def generate():
    full = read('tapes','late')
    other = read('tapes','neutral')
    def unit(g,k):
        d,v = full[g,k]['data'],other[g,k]['data']
        t = full[g,{'Queue':'Flexible','Flexible':'Queue'}.get(k,k)]['data']
        require(d['x'][:24]==v['x'][:24] and d['y'][:24]==v['y'][:24]==t['y'][:24],'prefix')
        model,loading = measure(restore,'trained',10000)
        first = same_inputs('early',d,v,t)
        (prior,raw),c = measure(solve,*first,model,6,None,False,True)
        branches = {'early':dict(prior,cost=c)}
        for name in ('advance','repeat','neutral','suppress','exchange','fresh','long','restore'):
            x,y = same_inputs(name,d,v,t)
            old = None if name in ('fresh','long') else raw
            (model_info,_),cost = measure(solve,x,y,model,12 if name=='long' else 6,
                                         old,name=='repeat',False)
            branches[name] = dict(model_info,cost=cost)
        require(all(branches['advance'][key]==branches['restore'][key]
                    for key in ('model','profiles','parent','evidence')),'restoration')
        return dict(g=g,k=k,sha=digest(raw),size=len(raw),loading=loading,branches=branches)
    archive('revision','late',unit)


if __name__=='__main__':
    generate()
