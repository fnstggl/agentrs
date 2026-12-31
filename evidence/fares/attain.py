"""What could the submitted bank have earned with a fresh legal sign?"""
import sys
import numpy as np
from . import host,search,port
from .records import read,archive,measure,require,digest


def signed(bank,x,y,paths):
    z=search.simulate(bank,x).astype(int)
    positive=np.minimum(4,abs(z-y)).sum(1)
    negative=np.minimum(4,abs(z+y)).sum(1)
    head=np.where(negative<positive,-1,1)
    goals=np.hstack([search.simulate(bank,a)for a,b in paths])
    expected=np.hstack([b for a,b in paths])
    hits=(4-np.minimum(4,abs(head[:,None]*goals-expected))).sum(1)
    return head,hits,(z!=np.abs(y)).sum(1),goals


def support(t,f,g,n,paths,truth):
    out={}
    x,y=t['x'][:n],t['y'][:n]
    suffix='-cold'if n==32 else ''
    base=g['arms']['guide'+suffix][str(n)]
    for m,v in f['arms'].items():
        if m.endswith('-cold')!=(n==32):
            continue
        key=m.removesuffix('-cold')
        w=v['work']
        bank=np.frombuffer(bytes.fromhex(w['proposals']),'u1').reshape(-1,26)
        a=np.vstack([bank,search.pack(v['s'])])
        exact=np.all(bank==truth,axis=1)
        q=np.all(bank[:,2:]==truth[2:],axis=1)&(bank[:,0]>1)if truth[0]>1 else exact
        head,hits,errors,goals=signed(a,x,y,paths)
        mark=g['arms'][m][str(n)]
        require(mark['hits']==hits[-1] and mark['head']==head[-1] and
                goals[-1].tobytes().hex()==mark['features'] and
                errors[:-1].tolist()==w['errors'],'projected or paid')
        high=int(max(hits[:-1]))
        order=np.flatnonzero(hits[:-1]==high)
        top=errors[:-1]==min(errors[:-1])
        out[key]=dict(exact=bool(exact.any()),groups=bool(q.any()),head=head.tolist(),
                      attainable=high if mark['ok']else 0,conditional=int(max(hits[:-1][top])),
                      maximum=order.tolist(),hits=hits.tolist(),unique=len(np.unique(bank,axis=0)),
                      deployed=mark['q'],different=mark['artifact']!=base['artifact'],
                      behavior=mark['features']!=base['features'],sha=digest(bank.tobytes()),
                      ticks=int((sum(np.size(u)for u,v in paths)+np.size(x))*len(a)))
    return out


def unit(t,f,g):
    a,b=t['g'],t['k']
    paths=host.goals(a,b)
    truth=search.pack(host.device(a,b)[0])
    payload={}
    for n in (16,32):
        rows,fee=measure(support,t,f,g,n,paths,truth)
        payload[n]=dict(rows=rows,cost=fee)
    return dict(g=a,k=b,sha=t['sha'],scores=payload)


if __name__=='__main__':
    for b in sys.argv[1:]:
        t=read('buy-'+b)
        f=read('guided-'+b)
        g=read('grade-guided-'+b)
        archive('attain-'+b,lambda i,k:unit(t[i,k],f[i,k],g[i,k]))
