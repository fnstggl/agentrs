"""Evaluator only. Compare every eligible subset with the achieved selection."""
import sys
import numpy as np
from .records import read,archive,measure,require
from . import host,partial


def diagnose(t,d,marks):
    g,k=t['g'],t['k']
    x,y=t['x'],np.array(t['y'])
    words=host.goals(g)
    gold=host.goal_bits(*host.device(g,k),words)
    out={}
    for base in ('own','gate'):
        for suffix in ('','-cold'):
            m=base+suffix
            spec=d['arms'][m]['spec']
            if len(spec)<3:
                out[m]=None
                continue
            mode,p,mask=spec
            a=[mode-4,p]
            support=partial.evaluate(a,x)!=y
            actual=partial.evaluate(a,words)!=gold
            out[m]={}
            for n in ((32,) if suffix else (16,32)):
                inv=(support[:,:n].mean((1,2))>.5).astype(np.uint8)
                hits=9216-(actual^inv[:,None,None]).sum((1,2)).astype(int)
                grade=marks['arms'][m][str(n)]
                require(hits[mask]==grade['hits'] and inv[mask]==grade['head'],'native')
                out[m][n]=dict(hits=hits.tolist(),inv=inv.tolist(),choice=mask,
                               best=int(hits.argmax()),met=int(np.max(hits)>=.95*9216))
    return out


def run(name):
    t,z,a=(read(m+'-'+name) for m in ('buy','gates','grade-gates'))
    def work(g,k):
        out,c=measure(diagnose,t[g,k],z[g,k],a[g,k])
        return dict(g=g,k=k,sha=t[g,k]['sha'],arms=out,cost=c)
    archive('gate-bank-'+name,work)


if __name__=='__main__':
    for name in sys.argv[1:]:
        run(name)
