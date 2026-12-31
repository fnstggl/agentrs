"""Execute the complete-search releases under the same caps and fresh sign rule."""
import sys
from .records import archive,read,measure,require
from .grade import evaluate
from .full import verify


def unit(t,f,previous,goal):
    verify(f,previous)
    require(t['sha']==f['sha'],'history')
    a,c=measure(evaluate,t,f['arms'],goal)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=a,cost=c)


if __name__=='__main__':
    for b in sys.argv[1:]:
        q=[read(stage+b) for stage in ('tapes-','full-','search-')]+[read('goals')]
        archive('finish-'+b,lambda g,k:unit(*[a[g,k] for a in q]))
