"""Measure every service decision on the same held words, memoizing only judging."""
import sys
import numpy as np
from . import host,grade
from .records import archive,digest,read,require,measure


def evaluate(d):
    x,y,z=host.goals(d['g'],d['k'])
    seen={}
    def one(v):
        key=v['sha'],v['head']
        require(digest(v['raw'].encode())==v['sha'],'graph')
        if key not in seen:
            f=grade.predict(v['raw'],x,y)*v['head']
            e=np.abs(f-z)
            seen[key]=dict(ae=int(e.sum()),prediction=digest(f.astype('i1').tobytes()),
                           error=digest(e.astype('u1').tobytes()),hits=int((e==0).sum()))
        row=seen[key]
        return dict(row,ok=v['ok'],q=1-row['ae']/98304 if v['ok'] else 0.)
    out={k:{a:{n:one(v)for n,v in calls.items()}for a,calls in arms.items()}
         for k,arms in d['work'].items()}
    early={a:one(calls['1'])for a,calls in d['early'].items()}
    early['live']=out['all']['live']['1']
    return dict(work=out,first=early,start=one(d['start']),executions=len(seen))


def unit(d):
    r,c=measure(evaluate,d)
    return dict(r,g=d['g'],k=d['k'],sha=d['sha'],cost=c)


if __name__=='__main__':
    for name in sys.argv[1:]:
        data=read('service-'+name)
        archive('grade-service-'+name,lambda g,k:unit(data[g,k]))
