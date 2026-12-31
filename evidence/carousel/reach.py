"""Reachable quality on the recorded paths, after release only."""
import sys
import numpy as np
from . import compose,host,credit
from .records import read,measure,require,archive


def inspect(t,z):
    goals=host.goals(t['g'],t['k'])
    truth=np.concatenate([y for x,y in goals])
    a={}
    for n,suffix in ((16,''),(32,'-cold')):
        table=z['arms']['learned'+suffix]['spec'][1]
        p=z['paths'][str(n)]
        for m,d in p.items():
            programs=d['programs']
            states=np.zeros((len(programs),15),np.int8)
            for j,links in enumerate(programs):
                for v in links:
                    states[j,(v-1)//2]=1+(v-1)%2
                require(links==compose.sparse(states[j]),'trajectory')
            field=np.concatenate([compose.simulate(table,states,x)for x,y in goals],1)
            measured=compose.simulate(table,states,t['x'])
            for b in ((16,32)if n==16 else (32,)):
                k=str(b)+suffix
                y=np.array(t['y'][:b])
                heads=credit.calibration(measured[None,:,:b],y[None])[0]
                hits=(((measured[:,:b]+heads[:,None])%7)==y).sum(1)
                if b==n:
                    require(hits.tolist()==d['agreements'],'paid counts')
                correct=((field+heads[:,None])%7==truth).sum(1)
                a.setdefault(k,{})[m]=dict(votes=correct.tolist(),heads=heads.tolist(),
                    best=int(correct.argmax()),hits=hits.tolist(),complete=bool(
                    np.all(states[-1]==1)or np.all(states[-1]==2)))
    return a


def unit(t,z):
    data,c=measure(inspect,t,z)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],results=data,cost=c)


if __name__=='__main__':
    for b in sys.argv[1:]:
        t,z=read('buy-'+b),read('assembly-'+b)
        archive('reach-'+b,lambda g,k:unit(t[g,k],z[g,k]))
