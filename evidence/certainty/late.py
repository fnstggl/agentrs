from lab.certainty import *
from lab.span import closure
G,Y,N=generate(4)
D,_=responses(G,Y,6)
def late(r,pos):
    b=closure(G[r].tolist(),Y[r].tolist(),[((),pos)])
    if len(b.rows)<=16+pos:return
    Z=[]
    for w in b.access[pos:]:
        s=np.zeros(len(r),int)
        for a in w:s=G[r,s,a]
        Z.append(Y[r,s])
    X=np.array(Z).T
    print(len(r),pos,len(b.rows),X.sum(1).max(),np.minimum(X.sum(0),len(r)-X.sum(0)).sum(),np.minimum(X.sum(0),len(r)-X.sum(0)).max(), (X!= (X.sum(0)>len(r)/2)).sum(1).max())
def go(r,t,p=0):
    if len(r)<=16+p:return
    if t==0:return late(r,p)
    X=D[r]
    j=np.abs(len(r)-2*X.sum(0,dtype=int)).argmin()
    for a in [0,1]:
        go(r[X[:,j]==a],t-1,p or a)
go(np.arange(len(G)),16)
