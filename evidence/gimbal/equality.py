"""Exact functional comparison for each beam nominee with a reproducible error word."""
from . import grade,host
from .records import DESIGNS,archive,measure,require,read
from .review.read_alias import witness
from .compile import emit


def examine(g,k,rows):
    truth=host.device(g,k)[0]
    raw=emit(truth)['raw']
    checks={}
    for b in DESIGNS:
        arms=rows[b][g,k]['arms']
        store={}
        for label,v in arms.items():
            word=witness(truth,v['s'])
            if word:
                w=word+[0]*(8-len(word))
                a,z=[grade.counts(q,[w])[0].tolist()for q in (raw,v['raw'])]
                require(next(j+1 for j in range(8) if a[j]!=z[j])==len(word),'witness')
                store[label]=dict(word=w,at=len(word),correct=a,reported=z)
            else:
                store[label]=dict(literal=v['s']==truth)
        checks[b]=store
    return checks


def unit(g,k,rows):
    z,c=measure(examine,g,k,rows)
    return dict(g=g,k=k,checks=z,cost=c)


if __name__=='__main__':
    rows={b:read('beam-'+b)for b in DESIGNS}
    archive('equality',lambda g,k:unit(g,k,rows))
