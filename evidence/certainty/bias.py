from certainty.bits import *
from math import exp
class Find(Root):
 def __init__(self,A,cost):
    super().__init__(A,17)
    self.c=[exp(-cost*len(w)) for w in words(6)]
 def seek(self,S,t,wide):
    a=S.bit_count()
    if a<=17:return True
    if a>17<<t:return False
    k=(S,t)
    if k in self.path:
        level,j=self.path[k]
        if j>=0:return True
        if level>=wide:return False
    self.visits+=1
    if self.visits>40000:raise OverflowError
    need=max(1,a-(17<<(t-1)))
    v=[]
    for j,b in enumerate(self.bits):
        m=(S&b).bit_count()
        m=min(m,a-m)
        if m>=need:v.append((-m*self.c[j],j))
    seen=set()
    for _,j in sorted(v):
        R=self.bits[j]&S
        if R in seen or S^R in seen: continue
        seen.add(R)
        if len(seen)>wide:break
        p,q=R,S^R
        if q.bit_count()>p.bit_count():p,q=q,p
        w=max(1,wide//len(seen))
        if self.seek(p,t-1,w) and self.seek(q,t-1,w):
            self.path[k]=(wide,j)
            return True
    self.path[k]=(wide,-1)
    return False
if __name__=='__main__':
 for i,r in enumerate(split(np.arange(len(G)),0,3)[:4]):
    for cost in (.02,.04,.06,.12,.18,.25):
        p=Find(D[r],cost)
        try:ok=p.seek((1<<len(r))-1,13,12)
        except OverflowError:ok='timeout'
        print(i,cost,ok,p.visits,flush=True)
        if ok==True:break
