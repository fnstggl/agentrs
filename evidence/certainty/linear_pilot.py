from lab.observables import basis
from explore import *
m=Counter()
for r in v:
    if len(r)<3 or joint(G[r],16) is not None:continue
    m[len(basis(G[r],Y[r],N[r]))]+=1
print('dimensions',m)
