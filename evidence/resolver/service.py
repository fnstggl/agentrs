"""Operational retention with earlier unrequested forecasts charged to their producer."""
from collections import Counter
import json
import sys
import numpy as np
from lab.resolver import refit
from .collect import ROOT,read,archive,measure,host
from .predict import priors,propose,condition,Evidence
from .product import gram,TERMS
from .induce import forecast,lib
from .distill import emit,available
from .quantize import optimize
from .syntax import rules
from .judge import evaluate
from work.route import canonical,digest,require,commit_once

METHODS = ('live','restart','rebuild','cache','counts')
TIMES = (4,8,16,32)


def init():
    raw=(ROOT/'learning.json').read_bytes()
    data=json.loads(raw)
    for h in range(4):
        available(tuple(propose(priors(data,h)[0])))
    lib()
    return data


def update(bits,plain,x,y,old):
    m=len(rules())
    n=len(x)
    hit = forecast(x[old:],TERMS[1:])==(np.array(y[old:])^y[0])[:,None]
    bits |= (1<<np.arange(old,n,dtype=np.uint32))@hit.astype(np.uint32)
    plain &= int(all((w[0]%2 if w else 0)==(t^y[0]) for w,t in zip(x[old:],y[old:])))
    v=np.empty((m,2,120))
    require(lib().marginal(m,120,n,3,bits.ctypes.data,v.ctypes.data)==0,'likelihood')
    return v,plain


def counted(v,plain,p):
    w = p[:,1:].reshape(len(p),len(rules()),2,1)*v[None]
    num = np.column_stack([p[:,0]*plain,w.sum(2).reshape(len(p),-1)])
    den = (p*np.r_[plain,v.sum(axis=2).ravel()]).sum(1)
    return num/den[:,None]


def serve(method,history,p):
    state,bits,old,seen,plain=None,None,0,None,1
    out={}
    for x,y in history:
        n=len(x)
        def request():
            nonlocal state,bits,seen,plain
            work=Counter()
            payload=b''
            if method in ('live','restart'):
                i=old if method=='live' else 0
                if i==0:
                    state=Evidence(p)
                m,_,_=state.absorb(x[i:],y[i:])
                work.update(rows=n-i,integrations=n-i,provisional=n-i)
                if method=='live':
                    payload=canonical([state.x,state.y,state.tape])+np.asarray(state.z).tobytes()
                    payload+=b''.join(z.tobytes() for z in state.state)
                else:
                    state=None
            elif method=='counts':
                if bits is None:
                    bits=np.zeros(len(TERMS)-1,dtype=np.uint32)
                v,plain=update(bits,plain,x,y,old)
                m=counted(v,plain,p)
                payload=bits.tobytes()+canonical([plain,n,y[0]])
                work.update(rows=n-old,integrations=1)
            else:
                i=old if method=='cache' else 0
                rows=forecast(x[i:],TERMS[1:])
                z=np.vstack([seen,rows]) if i else rows
                m=condition(x,z,np.array(y)^y[0],p)[0]
                if method=='cache':
                    seen=z
                    payload=seen.tobytes()+canonical([n])
                work.update(rows=n-i,integrations=1)
            pool,k=available(tuple(propose(p[0])))
            cross=m@gram()
            q=optimize(k,cross[0,pool],float(m[0]@cross[0]))
            work.update(q['work'])
            model=emit([TERMS[pool[i]] for i in q['v']],q['w'])
            fitted=refit(x,y)
            return dict(sha=model['sha'],size=model['bytes'],w=model['w'],terms=model['terms'],
                   head=fitted,prefix=digest(canonical([x,y])),memory=len(payload),
                   state=digest(payload),work=dict(work),belief=digest(m.tobytes()))
        d,c=measure(request)
        out[str(n)]=dict(**d,clock=c)
        old=n
    return out


def run():
    data,setup=measure(init)
    if not (ROOT/'service_setup.json').exists():
        commit_once(ROOT/'service_setup.json',canonical(setup)+b'\n')
    tapes,record=read('tapes','challenge'),read('distill','challenge')
    def unit(g,k):
        h=(g-593400)%4
        p=priors(data,h)
        tape=tapes[g,k]['data']
        requests={}
        offset=(g+host.LAWS.index(k))%len(METHODS)
        order=METHODS[offset:]+METHODS[:offset]
        for name in order:
            for schedule,deadlines in [('four',TIMES),('one',(32,))]:
                it=((tape['x'][:n],tape['y'][:n]) for n in deadlines)
                d,c=measure(serve,name,it,p)
                for n in deadlines:
                    if n in (16,32):
                        m=record[g,k]['caps'][str(n)]['models']['weighted']
                        require(d[str(n)]['sha']==m['sha'],'changed projection')
                requests[schedule+'-'+name]=dict(calls=d,cost=c)
        for arm,sc in requests.items():
            for n,d in sc['calls'].items():
                original=requests['four-live']['calls'][n]
                require(all(d[a]==original[a] for a in ('sha','head','prefix','belief')),
                        'decision '+arm+' '+n)
        return dict(g=g,k=k,h=h,order=order,requests=requests)
    archive('service','challenge',unit)


def grade():
    records=read('service','challenge')
    tapes=read('tapes','challenge')
    def check(g,k):
        t=tapes[g,k]['data']
        s=host.site(g,k)
        w=host.goals(g)
        truth=[2*host.target(s,u) for u in w]
        scores={}
        for arm,row in records[g,k]['requests'].items():
            out=scores[arm]={}
            for n,d in row['calls'].items():
                x,y=t['x'][:int(n)],t['y'][:int(n)]
                require(digest(canonical([x,y]))==d['prefix'],'history')
                p=emit(d['terms'],d['w'])
                z=evaluate(p['raw'],x,y,w,truth)
                require(z['head']==d['head'] and z['sha']==d['sha'],'fit')
                out[n]=dict(score=z['quality'],sha=digest(canonical(z)))
        return scores
    def unit(g,k):
        d,c=measure(check,g,k)
        return dict(g=g,k=k,grades=d,cost=c)
    archive('grade-service','challenge',unit)


if __name__=='__main__':
    {'run':run,'grade':grade}[sys.argv[1]]()
