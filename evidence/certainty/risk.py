from lab.certainty import *
G,Y,N=generate(4)
D,_=responses(G,Y,6)
def go(r,path,risk,maxd=16):
 if len(path)==maxd or len(r)==1:return [len(r)]
 X=D[r]
 z=X.sum(0,dtype=int)
 j=np.abs(len(r)-2*z).argmin()
 if len(r)>=17 and len(path)>=1:
    # Protect same-answer histories. Weight hard-to-falsify behaviors.
    q=np.minimum(z,len(r)-z)
    minority=np.where(z*2<=len(r),X,1-X)
    penalty=(minority.sum(1)+1.)**(-risk)
    m=penalty@X
    score=np.minimum(m,penalty.sum()-m)
    j=score.argmax()
 return go(r[X[:,j]==0],path+[j],risk)+go(r[X[:,j]==1],path+[j],risk)
for p in (.5,1,1.5,2,2.5,3,4):
 vals=go(np.arange(len(G)),[],p)
 print(p,len(vals),max(vals),sum(v>16 for v in vals),sorted(vals)[-10:],flush=True)
