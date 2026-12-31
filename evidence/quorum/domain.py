"""Post-pilot, test the whole mask domain and retain the first actual disagreement."""
import sys
from functools import lru_cache
import numpy as np
from . import host,grade
from .compile import emit
from .records import archive,measure,digest,read,require


@lru_cache(128)
def truth(raw):
    return np.array([grade.counts(raw,list(range(4096)),n)for n in (2,3,5)])


def assess(g,k,body,t,results,arms):
    d=host.device(g,k)
    expected=truth(emit(host.reference(d))['raw'])^(4095*d[2])
    rows={}
    for m in arms:
        for suf in ('','-cold'):
            label=m+suf
            v=body['arms'][label]
            require(v['sha']==digest(v['raw'].encode()),'bytes')
            raw=truth(v['raw'])
            for n,entry in results['arms'][label].items():
                require(entry['artifact']==v['sha'],'release')
                z=raw^(entry['head']*4095)
                wrong=np.bitwise_count(z^expected)
                first=[]
                for j in range(3):
                    choices=np.flatnonzero(wrong[j])
                    if not len(choices):
                        first.append(None)
                    else:
                        w=int(choices[0])
                        first.append([w,int(z[j,w]),int(expected[j,w])])
                replies=z[0,t['x']]
                gaps=np.flatnonzero(replies!=t['y'])
                rows[label+'/'+n]=dict(artifact=v['sha'],prefix=entry['prefix'],
                    misses=wrong.sum(1).tolist(),boards=(wrong>0).sum(1).tolist(),
                    first=first,contradiction=int(gaps[0])+1 if len(gaps) else None,
                    signature=digest(z.astype('<u2').tobytes()))
    return rows


def test(stage,b,arms):
    tapes,body,res=[read(name+'-'+b)for name in ('buy',stage,'grade-'+stage)]
    def unit(g,k):
        i=g,k
        rows,c=measure(assess,g,k,body[i],tapes[i],res[i],arms)
        return dict(g=g,k=k,rows=rows,cost=c)
    archive('domain-'+stage+'-'+b,unit)


if __name__=='__main__':
    stage,names,*buyers=sys.argv[1:]
    for b in buyers:
        test(stage,b,names.split(','))
