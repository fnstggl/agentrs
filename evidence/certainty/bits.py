from lab.certainty import *
from functools import lru_cache
import time
G,Y,N=generate(4)
D,_=responses(G,Y,6)
class Root:
 def __init__(self,A,cap=16):
    self.cap=cap
    self.bits=[int.from_bytes(x,'little') for x in np.packbits(A.T,axis=-1,bitorder='little')]
    self.nt=len(A)
    self.path={}
    self.visits=0
 def solve(self,S,t,wide):
    if S.bit_count()<=self.cap:return True
    if S.bit_count()>self.cap<<t:return False
    k=(S,t)
    if k in self.path:
        level,win=self.path[k]
        if win>=0:return True
        if level>=wide:return False
    self.visits+=1
    if self.visits>40000:raise OverflowError()
    a=S.bit_count()
    best=(self.cap<<(t-1))
    v=[(max(m,a-m),j) for j,b in enumerate(self.bits) if (m:=(b&S).bit_count()) and m<a and max(m,a-m)<=best]
    seen=set()
    for rank,(_,j) in enumerate(sorted(v)):
        R=self.bits[j]&S
        if R in seen or S^R in seen: continue
        seen.add(R)
        if len(seen)>wide:break
        p,q=R,S^R
        if q.bit_count()>p.bit_count():p,q=q,p
        w=wide if len(seen)==1 else max(1,wide//(len(seen)))
        if self.solve(p,t-1,w) and self.solve(q,t-1,w):
            self.path[k]=(wide,j)
            return True
    self.path[k]=(wide,-1)
    return False
def split(r,t,m):
 if t==m: return [r]
 X=D[r]
 j=np.abs(len(r)-2*X.sum(0,dtype=int)).argmin()
 return split(r[X[:,j]==0],t+1,m)+split(r[X[:,j]==1],t+1,m)
if __name__=='__main__':
 for m in (8,6,5,4,3):
    gs=split(np.arange(len(G)),0,m)
    for i,r in enumerate(gs[:len(gs)//2]):
        if m!=8 and i not in (0,54>>(8-m),89>>(8-m),127>>(8-m)):continue
        p=Root(D[r])
        try:ok=p.solve((1<<len(r))-1,16-m,28)
        except OverflowError:ok='timeout'
        if ok!=True or m!=8:print(m,i,len(r),ok,p.visits,flush=True)
