from .diagnose import *
from functools import lru_cache
from .live import choose

def solve(row,common):
    lib,trees,table,forms=common
    h,s=row['seed'],row['side']
    _,Y=source(h)[s]
    ids=row['ids'][:14]
    C,w=inverse(*common,X,ids,Y[ids])
    assert not w['truncated']
    A=rivals(lib,C,X,*row['reports'][:2])
    record=[]
    while len(ids)<16:
        if len(A)>1:
            j,worst=pick(A,ids)
        else:
            j,worst=next(k for k in row['ids'] if k not in ids),1
        record.append(dict(id=j,rivals=len(A),forecasts=A[:,j].tolist(),worst=worst))
        ids.append(j)
        A=A[abs(A[:,j]-Y[j])<=2.2e-6]
    restart,_=inverse(*common,X,ids,Y[ids])
    keep=[q for q in C if np.max(abs(normed(value(lib,q,X[ids]))-normed(Y[ids])))<=2.2e-6/abs(Y[-1]-Y[0])]
    prog=deploy([compile_vm(lib,q,D) for q in [keep[0],restart[0]]])
    err=[]
    for v in prog:
        a,b=choose(v[ids],Y[ids])
        err.append(float(np.max(abs(a*v+b-Y))/abs(Y[-1]-Y[0])))
    return dict(h=h,side=s,moves=record,left=len(A),maxerr=err)

if __name__=='__main__':
    lib,_=learn()
    common=(lib,*catalogue(lib,D),options(D))
    for row in map(json.loads,open('circuits/pilot.jsonl')):
        print(json.dumps(solve(row,common)),flush=True)
