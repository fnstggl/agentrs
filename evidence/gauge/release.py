"""Store actual D01 releases with the two invariant arithmetic tables factored out."""
import sys
from lab.regulated import build,PRODUCT,CURVE
from .records import canonical,digest,require,archive,read
from .grade import grade

TABLES=((canonical(list(PRODUCT)).decode(),'@product@'),(canonical(list(CURVE)).decode(),'@curve@'))


def expand(z):
    for values,key in TABLES:
        z=z.replace(key,values)
    return z


def compact(z):
    for values,key in TABLES:
        z=z.replace(values,key)
    return z


def emit(weights,output=1):
    v=build(weights,output)
    raw=v.dump()
    q=compact(raw)
    require(expand(q)==raw,'codec')
    return dict(weights=weights,output=output,raw=q,sha=digest(raw.encode()),
        nodes=len(v.ops),cells=len(v.initial),units=len(v.ops)+sum(len(a[2]) for a in v.ops if a[0]=='gather'))


def restore(v):
    raw=expand(v['raw'])
    require(raw==build(v['weights'],v['output']).dump() and v['sha']==digest(raw.encode()),'lock')
    return dict(v,raw=raw)


def evaluate(t,f,goals):
    arms={m:restore(v) for m,v in f['arms'].items()}
    r=grade(t,dict(f,arms=arms),goals)
    for suffix in ('','-cold'):
        for n,q in r['arms']['live'+suffix].items():
            a=r['arms']['restore'+suffix][n]
            b=r['arms']['sham'+suffix][n]
            require(q['artifact']==a['artifact'] and q['prediction']==a['prediction']==b['prediction'],
                    'sham')
    return r


if __name__=='__main__':
    goals=read('goals')
    for b in sys.argv[1:]:
        t,f=read('tapes-'+b),read('learn-'+b)
        archive('grade-learn-'+b,lambda g,k:evaluate(t[g,k],f[g,k],goals[g,k]))
