"""Second revision. Only the estimation prior changes from the assembly experiment."""
import sys
from . import edits,search,compose,matched,release
from .records import canonical,measure,digest,require,total,FIRST,archive,read

METHODS=('learned','identity','marginal','exchange')


def generate(h,m,rows,x,y):
    _,_,_,prior=search.start(x,y)
    if prior['direct']:
        return dict(programs=[[]],events=[],agreements=[len(y)],cumulative=[0.],
                    best=0,paid=0,parameter=None)
    q='learned' if m=='identity' else m
    return compose.path(h,q,rows,x,y,loader=matched.load)


def select(h,anchor,x,y,methods=METHODS):
    prefix=digest(canonical([x,y]))
    require(anchor['prefix']==prefix,'anchor')
    rows=anchor['spec'][1]
    paths={}
    out={}
    for m in methods:
        z,c=measure(generate,h,m,rows,x,y)
        paths[m]=dict(z,cost=c)
        picks={m:z['best']}
        if m!='identity':
            picks[m+'-paid']=z['paid']
        for name,j in picks.items():
            v,price=measure(edits.lower,[z['programs'][j],rows])
            out[name]=dict(v,work=dict(method=m,index=j),prefix=prefix,upstream=anchor['sha'],
                           emit=price,cost=total(anchor['cost'],c,price))
    if 'identity' in methods:
        require(out['identity']['raw']==out['learned']['raw'] and
                all(a==paths['identity'][j] for j,a in paths['learned'].items() if j!='cost'),
                'replay')
    out.update(release.interventions(out['learned']))
    return paths,out


def unit(t,a):
    arms={}
    paths={}
    for n,suffix in ((16,''),(32,'-cold')):
        anchor=a['arms']['medoid'+suffix]
        p,v=select(t['g']-FIRST,anchor,t['x'][:n],t['y'][:n])
        paths[n]=p
        arms.update({m+suffix:q for m,q in v.items()})
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,paths=paths,audit='learned')


if __name__=='__main__':
    for b in sys.argv[1:]:
        t,a=read('buy-'+b),read('challenge-'+b)
        archive('revised-'+b,lambda g,k:unit(t[g,k],a[g,k]))
