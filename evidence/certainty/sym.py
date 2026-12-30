from certainty.pressure import *
def go(r,t,power,weight,early,probes=()):
    if len(r)<=16:return []
    if t==0:return [(len(r),probes)]
    X=D[r]; z=X.sum(0,dtype=int)
    j=abs(len(r)-2*z).argmin()
    if t>early:
        m=np.where(z*2<=len(r),X,1-X)
        penalty=(1.+m.sum(1))**(-power)
        d=penalty@X
        score=np.minimum(d,penalty.sum()-d)*np.exp(-weight*L)
        j=np.argmax(score.round(11))
    return [v for i in (0,1) for v in go(r[X[:,j]==i],t-1,power,weight,early,probes+((int(j),i),))]
for pattern in [(0,0,0),(0,1,1),(0,0,1),(0,1,0)]:
 r=np.where((D[:,:3]==pattern).all(axis=1))[0]
 for p,w in [(1.2,.01),(1.2,.04),(1.2,.06),(1.2,.02),(1.,.03),(1.4,.02),(1.4,.005),(1.6,.01),(1.5,.05),(2.,.06),(1.,.08)]:
    a=go(r,13,p,w,4)
    print(pattern,p,w,[n for n,k in a],flush=True)
    if not a:break
