from lab.certainty import *
import sys
G,Y,N=generate(4)
D,_=responses(G,Y,6)
L=np.array([len(w) for w in words(6)])
def test(r,t,power,weight,early,probes=()):
    if len(r)<=17:return []
    if t==0:return [(len(r),probes)]
    X=D[r]; z=X.sum(0,dtype=int)
    j=abs(len(r)-2*z).argmin()
    if t>early:
        m=np.where(z*2<=len(r),X,1-X)
        penalty=(1.+m.sum(1))**(-power)
        d=penalty@X
        score=np.minimum(d,penalty.sum()-d)*np.exp(-weight*L)
        j=score.argmax()
    return [v for i in (0,1) for v in test(r[X[:,j]==i],t-1,power,weight,early,probes+((int(j),i),))]
if __name__=='__main__':
 for p in (0,.6,1.2):
    for w in (.01,.02,.04,.06,.09,.13,.25,.6):
        a=test(np.arange(len(G)),16,p,w,4)
        print(p,w,len(a),max([0]+[n for n,k in a]),sum(n-17 for n,k in a),flush=True)
