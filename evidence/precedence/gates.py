"""Choose a propagation circuit on exactly the prior candidate's paid prefix."""
import sys
import numpy as np
from . import partial,gatetrain,guide,fit
from .records import require,digest,canonical,read,archive,measure,FIRST,total

EDITS=('shift','paid','cut','full','random','wrong','sham','restore')
MODES=('gate','own','constant','gate-repeat')+tuple('gate-'+k for k in EDITS)


def menu(spec,x,y,w):
    m,p=spec
    if m<2:
        return {}
    bank=partial.evaluate(spec,x)
    f,loss=partial.features(m,bank,y)
    value=f@w
    live=int(np.argmax(value[:,0]))
    equal=[i for i in range(64) if i.bit_count()==live.bit_count()]
    wrong=min(equal,key=lambda i:(value[i,0],-i))
    plan=dict(gate=live,shift=int(np.argmax(value[:,1])),paid=int(np.argmin(loss)),cut=0,
              full=63,random=int(np.random.default_rng(490544+len(x)).integers(64)),wrong=wrong)
    return dict(value=value.tolist(),features=gatetrain.signature(f),loss=loss.tolist(),
                tests=64,choice=plan,forecasts=digest(bank.tobytes()))


def edit(spec,log,method):
    m,p=spec
    if m<2:
        return spec
    mask=log['choice'].get(method,log['choice']['gate'])
    if method in ('sham','restore'):
        p=[guide.RENAME[i] for i in p]
        mask=((mask<<1)&63)|(mask>>5)
    if method=='restore':
        undo=np.argsort(guide.RENAME).tolist()
        p=[undo[i] for i in p]
        mask=(mask>>1)|((mask&1)<<5)
    return [m+4,p,mask]


def issue(spec,log,method):
    return partial.issue(edit(spec,log,method))


def unit(t,h,rival,own):
    arms={}
    traces={}
    require(t['sha']==rival['sha']==own['sha']==digest(canonical([t['x'],t['y']])),'join')
    for n,suffix in [(16,''),(32,'-cold')]:
        x,y=t['x'][:n],t['y'][:n]
        prefix=digest(canonical([x,y]))
        z,fee=measure(partial.issue,[8,[]])
        arms['constant'+suffix]=dict(z,cost=fee,prefix=prefix)
        for label in ('gate','own','gate-repeat'):
            if label=='own':
                parent=own['arms']['anchor'+suffix]
            else:
                parent=rival['arms']['rival'+suffix]
            if label=='gate-repeat':
                a,b=measure(fit.release,x,y,'rival')
                require(all(parent[k]==v for k,v in a.items()),'reconstruct parent')
                parent=dict(a,cost=b)
            require(parent['prefix']==prefix,'prior timing')
            w,load=measure(gatetrain.prior,h)
            log,bill=measure(menu,parent['spec'],x,y,w)
            key=label+suffix
            traces[key]=dict(log,parent=parent['sha'],weights=gatetrain.signature(w),
                             load=load,prior=parent['cost'],cost=bill)
            for method in (('gate',)+EDITS if label=='gate' else ('gate',)):
                tag=label+('-'+method if method!='gate' else '')+suffix
                z,fee=measure(issue,parent['spec'],log,method)
                arms[tag]=dict(z,prefix=prefix,source=key,emit=fee,
                               cost=total(parent['cost'],load,bill,fee))
        require(arms['gate'+suffix]['raw']==arms['gate-repeat'+suffix]['raw']==
                arms['gate-restore'+suffix]['raw'],'identity')
        require(all(traces['gate-repeat'+suffix][k]==v for k,v in traces['gate'+suffix].items()
                    if k not in ('cost','load','prior')),'state')
    require(set(arms)=={m+s for m in MODES for s in ('','-cold')},'membership')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,traces=traces)


def run(name):
    data=read('buy-'+name)
    r=read('rivals-'+name)
    p=read('preserve-'+name)
    archive('gates-'+name,lambda g,k:unit(data[g,k],g-FIRST,r[g,k],p[g,k]))


if __name__=='__main__':
    for name in sys.argv[1:]:
        run(name)
