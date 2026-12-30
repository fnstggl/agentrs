"""Measure reusable subexpressions at real prediction deadlines."""
from collections import Counter
import json
from pathlib import Path
from random import Random
import resource
import sys
from time import process_time,monotonic
import numpy as np
import torch
from torch.nn import functional as F
from lab.graph import Program,check
from lab.ordinal import Revision
from work.route import digest,canonical,commit_once
from .archive import read,HISTORIES
from .fit import configure,restore,tensors
from . import host,project,features,structure
from .adapt import from_rows,DESCRIPTORS
from .compile import build,encode

ROOT=Path(__file__).parent
ARMS=('retain','memo','erase','fresh','accumulate','solve','counter')
DEADLINES=(4,8,16,32)


def fixed(model,m,x):
    norm=x.square().mean(-1).sqrt()
    scale=1+norm
    v=torch.stack([m/scale,m/scale,m*0,norm,m*0],-1)
    layer=model.send[0]
    return F.linear(v,layer.weight[:,:5],layer.bias)


def revise(model,m,x,initial,static):
    b,n,k=x.shape
    state=initial[:,:,None,:].expand(-1,-1,2,-1).reshape(2*b*k,-1)
    norm=x.square().mean(-1).sqrt()
    scale=1+norm
    dx=x.transpose(1,2)/scale[:,None,:]
    heads=[]
    for i in range(3):
        if i==0:
            layer=static+model.send[0].weight[:,5]*n**-.5
            signal=model.send[2](model.send[1](layer))
        else:
            score=m+(x@w.unsqueeze(-1)).squeeze(-1)
            var=(x.square()@w.square().unsqueeze(-1)).squeeze(-1)
            signal=model.send(torch.stack([score/scale,m/scale,(score-m)/scale,
                         norm,var,torch.full_like(norm,n**-.5)],-1))
        signal=signal/n**.5
        one=dx@signal[:,:,:8]
        two=dx.square()@signal[:,:,8:]
        update=torch.stack((torch.cat([one,two],-1),torch.cat([-one,two],-1)),2)
        state=model.revise(update.reshape(b*k*2,-1),state)
        z=model.rank(state.reshape(b,k,2,-1)).squeeze(-1)
        w=(z[:,:,0]-z[:,:,1]).tanh()
        heads.append(w[0].numpy())
    return heads


def elements(x):
    return int(x.numel()*x.element_size())


def code(spec):
    return project.build(spec) if spec else build([])


@torch.no_grad()
def stream(arm,source,paid,tasks,order):
    start,t=process_time(),monotonic()
    neural=arm in ARMS[:4]
    model=None
    if neural:
        model=Revision().eval()
        model.load_state_dict(source)
    counts=Counter()
    past=0
    log={}
    cache={}
    gram=np.eye(84)*12 if arm=="accumulate" else None
    right=np.zeros(84) if arm=="accumulate" else None
    prefix=[]
    refused=False
    for n in order:
        incoming=paid[past:n]
        prefix.extend(incoming)
        check(len(prefix)==n)
        tick=process_time()
        if not past:
            head=1-prefix[0][2]
        retained=len(canonical(prefix))
        spec=[]
        if arm!='counter':
            if arm in ('fresh','solve'):
                m,x,d=from_rows(prefix)
                counts['features']+=n
            else:
                questions=[s[:2] for s in incoming]
                z,phi=features.matrix(questions)
                u=2*(np.array([s[2] for s in incoming])^head)-1
                next_m=((z+.5)*u).astype('f')[None,:]
                next_x=(phi*u[:,None]).astype('f')[None,:,:]
                counts['features']+=len(incoming)
                if arm=='accumulate':
                    gram+=next_x[0].astype(float).T@next_x[0]
                    right+=next_x[0].astype(float).T@(.5-next_m[0])
                    retained+=gram.nbytes+right.nbytes
                    matching=bool(np.all(next_m>=0)) and (matching if past else True)
                else:
                    m=np.concatenate([m,next_m],1) if past else next_m
                    x=np.concatenate([x,next_x],1) if past else next_x
                    d=DESCRIPTORS[None]
                    retained+=m.nbytes+x.nbytes
            if arm!='accumulate':
                matching=bool(np.all(m>=0))
            if not matching:
                if neural:
                    a,b,c=tensors(m,x,d)
                    if arm=='fresh':
                        estimates=model(a,b,c)
                        heads=[w[0].numpy() for w,s in estimates]
                        counts['static']+=n
                    elif arm=='erase':
                        heads=revise(model,a,b,model.initial(c),fixed(model,a,b))
                        counts['static']+=n
                    else:
                        # Both algorithms cache exactly the same pure functions.
                        if 'initial' not in cache:
                            cache['initial']=model.initial(c)
                        seen=cache['fixed'].size(1) if 'fixed' in cache else 0
                        new=fixed(model,a[:,seen:],b[:,seen:])
                        cache['fixed']=torch.cat((cache['fixed'],new),1) if seen else new
                        retained+=elements(cache["fixed"])+elements(cache["initial"])
                        counts['static']+=n-seen
                        heads=revise(model,a,b,cache['initial'],cache['fixed'])
                    counts['rounds']+=3
                else:
                    if arm=='solve':
                        r=x[0].astype(float)
                        gram=r.T@r+12*np.eye(84)
                        right=r.T@(.5-m[0])
                    heads=[np.linalg.solve(gram,right)]*3
                    counts['solves']+=1
                path=structure.path(heads)
                counts['options']+=sum(q['options'] for q in path)
                spec=project.quantize(structure.dense(path[-1]))
        key=digest(canonical(spec))
        if key!=cache.get('signature'):
            raw=code(spec).dump()
            cache.update(signature=key,raw=raw)
            counts['compile']+=1
        raw=cache['raw']
        retained+=len(raw)+len(key)
        vm=Program.load(raw)
        fit=1-prefix[0][2]
        check(fit==head)
        outputs=[vm.run(encode(a,b))[-1]^fit for a,b in tasks[n]]
        used=process_time()-start
        refused|=used>2. or retained>1<<20
        log[str(n)]=dict(answer=outputs,hash=digest(raw.encode()),head=head,bytes=retained,
                   cpu=used,work=process_time()-tick,miss=refused)
        past=n
    return dict(cost=counts,record=log,cpu=process_time()-start,wall=monotonic()-t)


def run(h):
    check(h in HISTORIES)
    root=ROOT/f'service-{h}.json'
    if root.exists():
        check(json.loads(root.read_bytes())['history']==h)
        return
    agent=restore(h,10000)[0][0][0]
    source=agent.state_dict()
    rng=Random(136150+h)
    data=[]
    for r in read('rivals',h):
        g,k=r['group'],r['kind']
        z,f=host.draw(g)[k]
        tasks={n:host.stream(g,f'request-{n}',16,10) for n in DEADLINES}
        for order in (DEADLINES,(32,)):
            mix=rng.sample(ARMS,len(ARMS))
            records={a:stream(a,source,r['paid'],tasks,order) for a in mix}
            for n in order:
                answers=[host.answer(z,f,*q) for q in tasks[n]]
                for u in records.values():
                    p=u['record'][str(n)]
                    actual=p.pop('answer')
                    p.update(correct=0 if p['miss'] else sum(x==y for x,y in zip(actual,answers)),
                             outputs=digest(bytes(actual)))
                for a,b in [('retain','memo'),('accumulate','solve')]:
                    p,q=[records[tag]['record'][str(n)] for tag in (a,b)]
                    check(p['hash']==q['hash'] and p['outputs']==q['outputs'])
            data.append(dict(g=g,k=k,order=order,arms=mix,records=records))
    obj=dict(history=h,rows=data,peak=resource.getrusage(0).ru_maxrss,model=sum(elements(v) for v in source.values()))
    commit_once(root,canonical(obj)+b'\n')
    print(h,len(data),flush=True)


if __name__=='__main__':
    configure()
    start=process_time()
    structure.gram()
    print("public setup",process_time()-start,flush=True)
    for h in sys.argv[1:]:
        run(int(h))
