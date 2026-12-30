from lab.certainty import *
from collections import Counter
G,Y,N=generate(4)
D,_=responses(G,Y,6)
def greedy(r,depth):
    if len(r)<=16 or not depth:return len(r)
    X=D[r]
    j=np.abs(len(r)-2*X.sum(0,dtype=int)).argmin()
    return max(greedy(r[X[:,j]==0],depth-1),greedy(r[X[:,j]==1],depth-1))
def run(r,depth,p):
    if len(r)<=16: return []
    if depth==0:return [len(r)]
    X=D[r]; z=X.sum(0,dtype=int);j=np.abs(len(r)-2*z).argmin()
    if len(r)>64 and 6<=depth<=12:
        score=len(r)
        for a in np.argsort(abs(len(r)-2*z),kind='stable')[:p]:
            if z[a] in (0,len(r)):break
            risk=max(greedy(r[X[:,a]==0],depth-1),greedy(r[X[:,a]==1],depth-1))
            if risk<score:score=risk;j=a
            if score<=16:break
    return run(r[X[:,j]==0],depth-1,p)+run(r[X[:,j]==1],depth-1,p)
for p in [4,12,64]: print(p,run(np.arange(len(G)),16,p),flush=True)
