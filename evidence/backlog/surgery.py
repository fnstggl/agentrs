"""A real intervention on a denial write. Keep direct controls unchanged."""
import sys
from copy import deepcopy
from .records import archive,measure,total,read,require
from .compile import emit


def modify(spec,arm):
    s=deepcopy(spec)
    if arm!='intact' and s[0]==-1:
        slot=2 if arm=='sham' else 0
        prev=s[2][0][slot]
        s[2][0][slot]=0 if prev else slot+2
        if arm=='restore':
            s[2][0][slot]=prev
    return emit(s)


def unit(r):
    v=r['arms']['live']
    arms={}
    for m in ('intact','cut','sham','restore'):
        if m=='restore':
            def reinsert():
                s=deepcopy(arms['cut']['spec'])
                if s[0]==-1:
                    s[2][0][0]=v['spec'][2][0][0]
                return emit(s)
            z,c=measure(reinsert)
        else:
            z,c=measure(modify,v['spec'],m)
        if m in ('intact','restore'):
            require(z['sha']==v['sha'] and z['raw']==v['raw'],'restore')
        elif v['spec'][0]==-1:
            require(v['sha']!=z['sha'] and z['charge']==v['charge'],'sized edit')
        cost=total(arms['cut']['cost'] if m=='restore' else v['cost'],c)
        arms[m]=dict(z,cost=cost,prefix=v['prefix'],work=dict(source=v['sha'],edit=c))
    return dict(g=r['g'],k=r['k'],sha=r['sha'],arms=arms)


if __name__=='__main__':
    for name in sys.argv[1:]:
        fitted=read('learned-'+name)
        archive('surgery-'+name,lambda g,k:unit(fitted[g,k]))
