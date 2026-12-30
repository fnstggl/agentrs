from lab.span_policy import cells,complete
from lab.certainty import generate,responses
from collections import Counter
from lab.span import closure
G,Y,N=generate(4)
D,_=responses(G,Y,6)
freq=Counter()
t=Counter()
for r,p in cells(D):
    freq[len(r)]+=1
    if len(r)>1:
        b=closure(G[r].tolist(),Y[r].tolist(),p)
        extra=len(set(b.access)-set(w for w,y in p))
        t[extra]+=1
        complete(p,b.access)
print(freq,t,sum(freq.values()),sum(k*n for k,n in freq.items()))
