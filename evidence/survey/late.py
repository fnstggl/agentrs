"""Replay or revise from the same frozen sixteen. Actions beyond 24 are explicit."""
import sys
import numpy as np
import torch
from lab.traverse import execute,fit as sign
from .links import simple
from .grammar import derive,masks,ranking
from .reason import encode,combine
from .relate import compress,expand,policy
from .records import FIRST,read,archive,digest,canonical,measure,require
from .port import prices,history

CROSS=[0,2,0,1,1,2,3,0,3,2,2,1]


def texts(t,branch):
    x,y=t['x'],t['y']
    if branch=='cross':
        from .host import install,device
        send=device(install(t['g'],t['k']))
        a=x[:16]+x[2:10]+[[w[0],*CROSS] for w in x[2:10]]
        d=[send(w) for w in a]
        require(d[:24]==y[:16]+y[2:10],'clone')
    else:
        q=list(range(16))
        if branch=='actual':
            q+=list(range(16,32))
        elif branch=='late':
            q+=list(range(2,10))+list(range(16,24))
        elif branch=='repeated':
            q+=list(range(2,16))+[2,3]
        else:
            require(branch=='neutral','branch')
            q+=[2]*16
        a,d=[x[i] for i in q],[y[i] for i in q]
    history(a,d,32)
    return dict(x=a,y=d,sha=digest(canonical([a,d])),prices=prices(32),
                new_actions=480 if branch=='cross' else 0)


def synthesis(x,y,group,prefer=None):
    control=simple(x,y)
    if control:
        return control,dict(choice='simple')
    options=derive(x,y)
    labels=np.asarray([z[1] for z in options])
    unique,ids=np.unique(masks(labels,len(x)),axis=0,return_inverse=True)
    net,h=policy(group)
    grid=torch.as_tensor(unique.reshape(-1,24,24),dtype=torch.float32)
    with torch.no_grad():
        z=((net(grid)-net(-grid))*.5).numpy().reshape(unique.shape)
    loss,fields=ranking(unique,z)
    choices=[r['code'] for r,_,_ in options]
    if prefer is not None and prefer in choices:
        choice='retained'
        i=choices.index(prefer)
    else:
        choice='ranking'
        i=int(loss[ids].argmin())
    spec=dict(kind='program',code=choices[i],field=fields[ids[i]].astype(int).tolist())
    return spec,dict(weights=h,bank=choices,loss=loss[ids].tolist(),scores=digest(z.tobytes()),
                     choice=choice,index=i)


def decide(x,y,group,prior=None):
    if prior:
        z=execute(prior['raw'],x)
        hit=(sign(z,y)*z==y).all(1)
        if hit.all():
            return prior['spec'],dict(choice='unchanged',first=None)
        first=int(np.flatnonzero(~hit)[0])+1
        require(first>16,'past')
        spec,info=synthesis(x,y,group,prior['spec'].get('code'))
        return spec,dict(info,first=first)
    return synthesis(x,y,group)


def branch_run(t,b,graph,group):
    source,ingest=measure(texts,t,b)
    result={}
    for n in [24,32]:
        x,y=source['x'][:n],source['y'][:n]
        log=dict(prefix=digest(canonical([x,y])),prices=prices(n))
        for name,prior in [('revised',graph),('fresh',None)]:
            (spec,info),c=measure(decide,x,y,group,prior)
            record,fee=measure(encode,spec)
            record['raw']=compress(record['raw'])
            log[name]=dict(record,fit=c,emission=fee,cost=combine([c,fee]),log=info)
        result[str(n)]=log
    return dict(tape=source,construction=ingest,calls=result)


def unit(t,selected):
    require(t['sha']==selected['sha'],'history')
    graph=selected['arms']['live']
    names=['actual','repeated','neutral','late']
    if t['buyer']=='strips':
        names.append('cross')
    results={b:branch_run(t,b,graph,t['g']-FIRST) for b in names}
    return dict(g=t['g'],k=t['k'],sha=t['sha'],original=graph['sha'],cases=results)


if __name__=='__main__':
    for b in sys.argv[1:]:
        t=read('tapes-'+b)
        selected=read('learn-'+b)
        archive('late-'+b,lambda g,k:unit(dict(t[g,k],buyer=b),selected[g,k]))
