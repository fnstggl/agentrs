"""All legal three-leaf arithmetic, grouped by equal values on a separating grid."""
from itertools import permutations,product,combinations
import numpy as np

OPS=(np.add,np.subtract,np.minimum,np.maximum)


def make_grid():
    # An anchored order-three interaction expansion determines every expression.
    grid=[(0,)*6]
    for k in (1,2,3):
        for group in combinations(range(6),k):
            for values in product((-3,-2,-1,1,2,3),repeat=k):
                row=[0]*6
                for j,v in zip(group,values):row[j]=v
                grid.append(row)
    return np.array(grid,dtype=np.int8)


def evaluate(form,rows):
    x=rows.T
    a,b,c,u,v,d=form
    if d:return OPS[v](x[a],OPS[u](x[b],x[c]))
    return OPS[v](OPS[u](x[a],x[b]),x[c])


def classes():
    grid=make_grid()
    forms=[]
    bind=[]
    seen={}
    for row,ops,d in product(permutations(range(6),3),product(range(4),repeat=2),range(2)):
        f=(*row,*ops,d)
        key=evaluate(f,grid).tobytes()
        if key not in seen:
            seen[key]=len(forms)
            forms.append(f)
        bind.append(seen[key])
    return forms,np.array(bind),np.array([np.frombuffer(k,dtype=np.int8) for k in seen])


def matrix(forms,rows):
    return np.stack([evaluate(t,rows) for t in forms]).T.copy()
