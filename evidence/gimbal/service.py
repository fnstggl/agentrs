"""One call at a time, with only the paid prefix and explicitly encoded memory."""
import json
import numpy as np
from . import diagnose as d,port,host,grade
from .review import hub as h
from .records import require,measure,canonical,digest,archive,read
from .compile import emit

STEPS=(16,20,24,32)
MODES=('fresh','single','increment','cache','fast','final')


def tag(x,y):
    return digest(canonical([x,y])).encode()


def remember(post):
    return b''.join(v.astype('<f8').tobytes()for v in (post.local,post.context))


def recall(post,memory):
    a=np.frombuffer(memory,dtype='<f8')
    n=post.local.size
    require(len(a)==n+post.context.size and not np.isnan(a).any(),'likelihood')
    post.local[:]=a[:n].reshape(post.local.shape)
    post.context[:]=a[n:]


def issue(x,y,mode,state):
    port.check(x,y)
    require(mode in MODES and len(x) in STEPS,'service')
    err=None
    data=b''
    why='start'
    m=0
    spec=None
    steps=0
    if state:
        m=state[0]
        require(mode in ('increment','cache','fast') and 16<=m<len(x) and
                state[1:65]==tag(x[:m],y[:m]),'changed prefix')
        why='reuse'
        if mode!='increment':
            spec=json.loads(state[65:])
            port.valid(spec)
            z=h.simulated(spec,x)
            a,b=grade.ols(z,np.asarray(y))
            err=float(np.mean(np.square(z*a+b-y)))
            if err>.135:
                spec=None
                why='rebuild'
    if spec is None:
        if mode in ('fresh','final','cache'):
            spec,w=h.solve(x,y)
            steps=w['steps']
        else:
            p=d.star(x,y)
            if m and mode=='increment':
                recall(p,state[65:])
            else:
                m=0
            p.consume(x[m:],y[m:])
            spec,_=p.release()
            steps=p.steps
            if mode=='increment':
                data=remember(p)
    if mode in ('cache','fast'):
        data=canonical(spec)
    if data:
        data=bytes([len(x)])+tag(x,y)+data
    work=dict(prior=digest(state),memory=digest(data),bytes=len(data),error=err,
              action=why,ticks=steps)
    return emit(spec),work,data


def unit(t,r):
    g,k=t['g'],t['k']
    goals=host.goals(g,k)
    out={}
    for mode in MODES:
        state=b''
        prior=()
        deeds={}
        for n in ((32,) if mode=='final' else STEPS):
            (v,w,state),c=measure(issue,t['x'][:n],t['y'][:n],mode,state)
            if mode in ('fresh','final') and n in (16,32):
                require(v['raw']==r['arms']['hub'+('-cold' if n==32 else '')]['raw'],'match')
            step=d.bill(t,v,c,w,goals,n,prior)
            prior=(step['cumulative'],)
            deeds[n]=step
        out[mode]=deeds
    for n in STEPS:
        require(out['single'][n]['body']==out['increment'][n]['body'],'prefix equality')
    return dict(g=g,k=k,sha=t['sha'],buy=t['cost'],arms=out)


if __name__=='__main__':
    t,r=read('buy-probe'),read('hub-probe')
    archive('service',lambda g,k:unit(t[g,k],r[g,k]))
