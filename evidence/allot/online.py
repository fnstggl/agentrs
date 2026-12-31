"""Sequential service for actual assignment requests with no hidden later data."""
import numpy as np
import torch
from work.route import canonical,digest,require
from .collect import read,archive,measure
from .evidence import BITS
from .sites import observations,infer,guard
from .ep_learn import restore
from .writer import compile_model
from lab.allot import execute,refit
from lab.allot_normal import integer

POLICIES = dict(retain=(3,True,True), ablate=(3,True,False), full=(6,True,False),
                fast=(1,True,False),carry=(1,True,True),plain=(3,False,True),
                ridge=(0,False,True),final=(3,True,True),final_empty=(3,True,False))


def increment(z,p,raw):
    x = z[0].numpy().reshape(-1,16).astype(float)/4
    target = (2*(p[0].numpy()@BITS)-1).ravel().astype(float)
    if raw:
        v = np.frombuffer(raw,dtype='<f8')
        gram,rhs,old = v[:256].reshape(16,16),v[256:272],v[272:]
    else:
        gram,rhs,old = np.eye(16),np.zeros(16),np.zeros(0)
    new = x[len(old):]
    gram = gram+new.T@new
    delta = target.copy()
    delta[:len(old)] -= old
    rhs = rhs+x.T@delta
    w = np.linalg.solve(gram,rhs)
    data = np.concatenate([gram.ravel(),rhs,target]).astype('<f8').tobytes()
    return integer(w),data


def serve(net,policy,prefixes):
    steps,learned,keep = POLICIES[policy]
    out = {}
    old,prior = None,None
    for x,y in prefixes:
        rule,z,p,info = observations(x,y)
        control,_ = guard(x,y)
        reuse = old is not None and (steps==0 or prior==rule)
        if not reuse:
            old = None
        if steps==0:
            w,data = increment(z,p,old)
        else:
            previous = None
            if old:
                previous = torch.from_numpy(np.frombuffer(old,dtype='<f8').copy().reshape(2,1,-1))
            w,_,_,pairs = infer(net,z,p,steps,learned,previous)
            data = torch.stack(pairs).numpy().astype('<f8').tobytes() if keep else None
        prior,old = rule,data
        model = control or dict(kind='induced',rule=rule,edit='none',v=w)
        raw = compile_model(model).dump()
        head = refit(execute(raw,x),y)
        out[str(len(x))] = dict(model=model,sha=digest(raw.encode()),bytes=len(raw),
            x_sha=digest(canonical([x,y])),head=head.tolist(),steps=steps,
            reuse=reuse,changed=bool(out and rule!=tuple(list(out.values())[-1]['rule'])),
            rule=rule,stored=len(data) if data else 0,state=digest(data) if data else None)
    return out


def run():
    net,c = measure(restore,'trained',10000)
    tapes = read('tapes','challenge')
    number = {key:i for i,key in enumerate(tapes)}
    def unit(g,k):
        t = tapes[g,k]['data']
        methods = list(POLICIES)
        i = number[g,k]%len(methods)
        order = methods[i:]+methods[:i]
        services = {}
        for name in order:
            final = name.startswith('final')
            def history():
                for n in ([32] if final else [4,8,16,32]):
                    yield t['x'][:n],t['y'][:n]
            rec,bill = measure(serve,net,name,history())
            ok = bill['cpu']<=(15 if final else 30) and bill['kib']<=4194304
            services[name] = dict(decisions=rec,cost=bill,eligible=ok)
        return dict(g=g,k=k,order=order,setup=c if number[g,k]==0 else None,services=services)
    archive('service','challenge',unit)


if __name__=='__main__':
    run()
