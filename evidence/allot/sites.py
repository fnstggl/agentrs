"""One route for learned, unadjusted, repeated and prefix-conditioned assignments."""
import sys
import numpy as np
import torch
from .collect import read,archive,measure,CACHE
from .evidence import rules,encode,signs
from .ep_learn import restore
from .inverse import static
from .writer import compile_model
from .train import token
from lab.allot_normal import integer
from work.route import canonical,digest,commit_once,require

OPTIONS = dict(live=('trained',10000,6),analytic=('analytic',10000,6),
               extended=('analytic',10000,48),early=('trained',100,6),
               middle=('trained',1000,6),scramble=('rotate',10000,6))


def observations(x,y,bank=None):
    if bank is None:
        bank = rules()
    ids,mass,info = encode(x,y,bank)
    j = int(np.argmax(info['mass']))
    z = torch.from_numpy(signs(ids))[None]
    p = torch.from_numpy(mass[j])[None]
    return bank[j],z,p,dict(**info,selected=j,trace=digest(ids.tobytes()+mass.tobytes()))


def infer(net,z,p,steps,adjust,old=None):
    with torch.no_grad():
        path,cov,sites = net(z,p,steps,adjust,old)
    mu,v = path[-1,0].numpy(),cov[0].numpy()
    record = dict(steps=steps,params=token(net),adjust=adjust,
                  mean=mu.tolist(),cov=digest(v.tobytes()),
                  trajectory=digest(path.numpy().tobytes()),
                  retained=digest(b''.join(s.numpy().tobytes() for s in sites)))
    return integer(mu),record,v,sites


def guard(x,y):
    candidates = static(x,y)
    limit = 1.5 if len(x)<=16 else 2.5
    chosen = next((s for s in ('base','static') if candidates[s][2]<=limit),None)
    control = None
    if chosen:
        k,v,_ = candidates[chosen]
        control = dict(kind=k,v=v)
    return control,candidates


def edited(group,model):
    out = {group:model}
    for label in ('cut','sham','restore'):
        name = label if group=='live' else group+'_'+label
        q = model.copy()
        if label!='restore' and model['kind']=='induced':
            q['edit'] = label
        out[name] = q
    return out


def materialize(choices):
    folder = CACHE/'graphs'
    folder.mkdir(parents=True,exist_ok=True)
    for m in choices.values():
        prog = compile_model(m)
        raw = prog.dump().encode()
        m.update(sha=digest(raw),bytes=len(raw),ops=len(prog.ops),cells=len(prog.initial))
        commit_once(folder/m['sha'],raw)


def make(x,y):
    expected = [[[],[]],[[0],[0]]]
    require(len(x)==len(y) and x[:2]==expected and len(x) in (16,32),'paid input')
    rule,z,p,info = observations(x,y)
    control,static_scores = guard(x,y)
    choices,paths = {},{}
    for name,(mode,n,steps) in OPTIONS.items():
        net = restore(mode,n)
        w,path,_,_ = infer(net,z,p,steps,mode!='analytic')
        paths[name] = path
        model = dict(kind='induced',rule=rule,edit='none',v=w) if not control else control.copy()
        choices.update(edited(name,model))
    materialize(choices)
    for name in OPTIONS:
        prefix = '' if name=='live' else name+'_'
        require(choices[name]==choices[prefix+'restore'],'model restoration')
        require(choices[prefix+'sham']['ops']==choices[prefix+'cut']['ops'],'sham cost')
    return dict(models=choices,bill=dict(paths=paths,static=static_scores,evidence=info,
                total_steps=sum(x[2] for x in OPTIONS.values()),proposals=len(choices)))


def run(buyer,stop=0):
    tapes = read('tapes',buyer)
    def unit(g,k):
        d = tapes[g,k]['data']
        caps = {}
        for n in (16,32):
            x,y = d['x'][:n],d['y'][:n]
            sha = digest(canonical([x,y]))
            out,cost = measure(make,x,y)
            require(sha==digest(canonical([x,y])),'changed evidence')
            caps[str(n)] = dict(sha=sha,cost=cost,**out)
        return dict(g=g,k=k,caps=caps)
    archive('sites',buyer,unit,stop)


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 0)
