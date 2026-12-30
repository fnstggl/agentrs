from lab.certainty import *
from collections import Counter
import time
G,Y,N=generate(4)
D,_=responses(G,Y,6)
class Planner:
 def __init__(self,cap=16):
    self.cap=cap
    self.calls=0
    self.memo={}
 def go(self,r,left):
    if len(r)<=self.cap:return True
    if len(r)>self.cap<<left:return False
    key=(r.tobytes(),left)
    if key in self.memo:return self.memo[key]
    self.calls+=1
    if self.calls>20000:raise OverflowError
    X=D[r]
    z=X.sum(0,dtype=int)
    seen=set()
    for j in np.argsort(abs(len(r)-2*z),kind='stable'):
        if z[j]==len(r) or z[j]==0:break
        if max(z[j],len(r)-z[j])>self.cap<<(left-1):break
        S=(X[:,j]==X[0,j])
        h=S.tobytes()
        if h in seen: continue
        seen.add(h)
        a,b=r[S],r[~S]
        if len(b)>len(a): a,b=b,a
        if self.go(a,left-1) and self.go(b,left-1):
            self.memo[key]=True
            return True
    self.memo[key]=False
    return False
def split(r,t):
 if t==8: return [r]
 X=D[r]
 j=np.abs(len(r)-2*X.sum(0,dtype=int)).argmin()
 return split(r[X[:,j]==0],t+1)+split(r[X[:,j]==1],t+1)
groups=split(np.arange(len(G)),0)
for idx,r in enumerate(groups):
 p=Planner()
 try:
    v=p.go(r,8)
 except OverflowError:
    v='exhausted'
 if p.calls>255 or v!=True:print(idx,len(r),v,p.calls,flush=True)
