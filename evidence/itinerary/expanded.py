"""Complete the declared control menu without changing any earlier fits."""
import sys
from .records import read,archive,measure,total,digest,require,canonical
from .compile import emit


def choice(y,v):
    answers=[c for pair in y for c in pair]
    votes=[answers.count(i)for i in range(4)]
    peak=None
    if v:
        details=v['work']
        peak=max(max(row)for row in details['controls'])
        for r in details.get('rounds',[]):
            peak=max(peak,r['best'][0][0])
    constant=peak is None or max(votes)>peak
    return dict(emit([-1,[]] if constant else v['spec']),
                work=dict(votes=votes,prior=peak,constant=constant))


def unit(t,f):
    arms={}
    for n,suffix in [(16,''),(32,'-cold')]:
        prefix=digest(canonical([t['x'][:n],t['y'][:n]]))
        for method in ('constant','one','library','random','climb'):
            key=method+suffix
            v=f['arms'].get(key)
            if method!='constant':
                require(v['prefix']==prefix,'matched data')
            z,w=measure(choice,t['y'][:n],v)
            arms[key]=dict(z,cost=w if not v else total(v['cost'],w),prefix=prefix)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms)


if __name__=='__main__':
    for b in sys.argv[1:]:
        t=read('buy-'+b)
        f=read('base-'+b)
        archive('expanded-'+b,lambda g,k:unit(t[g,k],f[g,k]))
