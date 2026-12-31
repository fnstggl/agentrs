"""The upstream table is fixed. Each path regenerates the full slate at every stage."""
import sys
from . import compose,edits,search
from .records import read,archive,canonical,digest,require,measure,total,FIRST

METHODS=('learned','identity','marginal','exchange','paid','random')


def generate(h,m,rows,x,y):
    _,_,_,prior=search.start(x,y)
    if prior['direct']:
        return dict(programs=[[]],events=[],agreements=[len(y)],cumulative=[0.],
                    best=0,paid=0,parameter=None)
    return compose.path(h,'learned' if m=='identity' else m,rows,x,y)


def choices(h,anchor,x,y):
    prefix=digest(canonical([x,y]))
    require(anchor['prefix']==prefix,'binding')
    rows=anchor['spec'][1]
    paths={}
    out={}
    for m in METHODS:
        z,c=measure(generate,h,m,rows,x,y)
        paths[m]=dict(z,cost=c)
        selectors={m:z['paid' if m in ('paid','random') else 'best']}
        if m in ('learned','exchange','marginal'):
            selectors[m+'-paid']=z['paid']
        if m=='learned':
            selectors['all']=len(z['programs'])-1
        for name,j in selectors.items():
            v,price=measure(edits.lower,[z['programs'][j],rows])
            out[name]=dict(v,work=dict(method=m,index=j),prefix=prefix,upstream=anchor['sha'],
                           emit=price,cost=total(anchor['cost'],c,price))
    require(out['identity']['raw']==out['learned']['raw'] and
            all(a==paths['identity'][j] for j,a in paths['learned'].items() if j!='cost'),
            'path replay')
    return paths,out


def unit(t,a,previous):
    arms={}
    paths={}
    for n,suffix in ((16,''),(32,'-cold')):
        anchor=a['arms']['medoid'+suffix]
        p,v=choices(t['g']-FIRST,anchor,t['x'][:n],t['y'][:n])
        for m in ('learned','exchange','marginal','paid'):
            chain=p[m]
            step=int(len(chain['events'])>0 and round(chain['cumulative'][1],12)>0)
            old=previous['arms'][m+suffix]
            require(chain['programs'][step]==[j for j in old['spec'][0] if j],'initial equivalence')
        paths[n]=p
        arms.update({m+suffix:r for m,r in v.items()})
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,paths=paths,audit='learned')


if __name__=='__main__':
    for b in sys.argv[1:]:
        t,a,c=[read(p+b) for p in ('buy-','challenge-','contact-')]
        archive('assembly-'+b,lambda g,k:unit(t[g,k],a[g,k],c[g,k]))
