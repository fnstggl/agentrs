"""Audit only. Count cells required under the full positive affine prior."""
import numpy as np
from scipy.optimize import linprog
from lab.optics_read import truth
for k,y in truth(list(range(9))).items():
 cells={tuple((j&m).bit_count() for m in (16,40,130,325)):t for j,t in enumerate(y)}
 X=np.array(list(cells))
 b=np.array(list(cells.values()))^y[0]
 A=np.column_stack((X,-np.ones(len(X))))*(1-2*b[:,None])
 critical=[]
 for i in range(len(X)):
    A[i]*=-1
    if linprog([0]*5,A_ub=A,b_ub=-np.ones(len(X)),bounds=(0,None)).success:critical.append(i)
    A[i]*=-1
 print(k,len(critical))
