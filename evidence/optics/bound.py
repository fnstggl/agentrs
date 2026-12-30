"""Post-hoc linear separability check. Privileged, never used by the buyer."""
from lab.optics_read import truth
from itertools import product
from collections import Counter
from scipy.optimize import linprog
import numpy as np
y=truth(list(range(9)))['stress']
print(Counter(zip(y,y[::-1])))
cells={tuple((j&m).bit_count() for m in (16,40,130,325)):t for j,t in enumerate(y)}
X=np.array(list(cells))
b=np.array(list(cells.values()))
A=np.column_stack((X,np.ones(len(X))))
result=linprog([0]*5,A_ub=A*(1-2*b[:,None]),b_ub=-np.ones(len(X)),bounds=(None,None))
print('separable',result.success,result.x)
for k in range(1,16):
    w=np.array(list(product(range(1,k+1),repeat=4)))
    low=(w@X[b==1].T).min(1)
    high=(w@X[b==0].T).max(1)
    if np.any(low>high):
        j=np.where(low>high)[0][0]
        print('first positive integer solution by max coefficient',k,w[j],low[j],high[j])
        break
