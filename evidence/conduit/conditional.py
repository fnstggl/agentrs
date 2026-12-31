"""Factorial generation and selection, with a separately charged full replay."""
import sys
from . import bank,guide
from .compile import emit
from .records import archive,read,require,digest,canonical,measure,total,FIRST
from .revise import priors

KINDS=('free','block','long')
RULES=('guided','first','center','blank','rotated','rehearsal','marginal','permute','product')


def group_key(kind,n):
    return kind+'-'+str(n)


def unit(t,params):
    arms={}
    banks={}
    for n in (16,32):
        x,y=t['x'][:n],t['y'][:n]
        for kind in KINDS:
            key=group_key(kind,n)
            z,c=measure(bank.generate,x,y,kind)
            seal=digest(canonical(z))
            banks[key]=dict(z,sha=seal,cost=c)
            for method in (RULES if kind!='long' else ('guided','center')):
                par,fee=params.get(method,params['guided'])
                if method in ('first','center'):
                    par=fee=None
                out,local=measure(bank.release,x,y,z,par,method)
                m=kind+'-'+method+('-cold' if n==32 else '')
                cost=total(c,local,*([fee] if fee else []))
                arms[m]=dict(out,cost=cost,bank=seal,build=local,load=fee)
                if n==16 and kind=='block' and method=='guided':
                    repeat,rc=measure(bank.generate,x,y,kind)
                    require(canonical(repeat)==canonical(z),'schedule')
                    r,l=measure(bank.release,x,y,repeat,par,method)
                    require(r==out,'choice')
                    arms['block-replay']=dict(r,cost=total(rc,l,fee),bank=seal,
                                               build=l,load=fee,regenerate=rc)
                    for edit in ('cut','sham','restore'):
                        spec=guide.change(out['spec'],out['work'],edit)
                        v,ec=measure(emit,spec)
                        if edit=='restore':
                            require(v['raw']==out['raw'],'insertion')
                        arms['block-'+edit]=dict(v,cost=total(cost,ec),bank=seal,
                            prefix=out['prefix'],reissue=ec,work=dict(parent=out['sha']))
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,banks=banks)


if __name__=='__main__':
    for name in sys.argv[1:]:
        t=read('buy-'+name)
        params={g:priors(g) for g in range(FIRST,FIRST+8)}
        archive('conditional-'+name,lambda g,k:unit(t[g,k],params[g]))
