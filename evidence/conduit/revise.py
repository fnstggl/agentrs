"""First revision. Cross credit, ordering and binding without altering the tapes."""
import sys
from . import teach,train,guide
from .records import archive,read,require,digest,canonical,measure,total,FIRST
from .compile import emit

METHODS=('guided','retrace','marginal','blank','unguided','rotated','rehearsal','permute','product','broad')
COLD=('guided','marginal','unguided','product','broad')


def priors(g):
    p,pc=measure(teach.frozen,g,1000)
    old,oc=measure(train.frozen,g,1000)
    init,ic=measure(teach.frozen,g,0)
    return dict(blank=(init['true'],ic),guided=(p['true'],pc),marginal=(old['true'],oc),
                unguided=(None,None),rotated=(p['shift'],pc),rehearsal=(p['repeat'],pc))


def unit(t,params):
    arms={}
    require(t['sha']==digest(canonical([t['x'],t['y']])),'join')
    for arm in METHODS+tuple(k+'-cold' for k in COLD):
        m=arm.removesuffix('-cold')
        n=32 if arm!=m else 16
        param,fee=params.get(m,params['guided'])
        z,c=measure(guide.release,t['x'][:n],t['y'][:n],param,m)
        if m=='retrace':
            require(all(arms['guided'][k]==v for k,v in z.items()),'restart identity')
        cost=total(c,fee) if fee is not None else c
        arms[arm]=dict(z,cost=cost,build=c,load=fee)
        if arm=='guided':
            for edit in ('cut','sham','restore'):
                spec=guide.change(z['spec'],z['work'],edit)
                r,bill=measure(emit,spec)
                key='guide-'+edit
                if edit=='restore':
                    require(r['raw']==z['raw'],'restore')
                arms[key]=dict(r,cost=total(cost,bill),reissue=bill,work=dict(parent=z['sha']),
                               prefix=z['prefix'])
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms)


if __name__=='__main__':
    for name in sys.argv[1:]:
        t=read('buy-'+name)
        params={g:priors(g) for g in range(FIRST,FIRST+8)}
        archive('revise-'+name,lambda g,k:unit(t[g,k],params[g]))
