"""Larger work purely to count unresolved laws, with no release or grade."""
import sys
from .records import DESIGNS,read,measure,digest,canonical,archive,require
from .review.rival import census


def report(t,b):
    caps={}
    for j,m in [(16,'rival'),(32,'rival-cold')]:
        x,y=t['x'][:j],t['y'][:j]
        q=b['arms'][m]['work']
        a,c=measure(census,x,y,2_000_000_000)
        if q['complete']:
            require(a['complete'] and q['candidates']==a['candidates'],'cross-check')
        require(a['candidates'] or not a['complete'],'true layout absent')
        caps[j]=dict(a,cost=c,prefix=digest(canonical([x,y])))
    return dict(g=t['g'],k=t['k'],sha=t['sha'],caps=caps)


if __name__=='__main__':
    for name in sys.argv[1:] or DESIGNS:
        records=read('buy-'+name)
        challenge=read('challenge-'+name)
        archive('census-'+name,lambda g,k:report(records[g,k],challenge[g,k]))
