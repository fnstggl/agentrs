from lab.certainty import *
from lab.span_policy import cells,complete
from lab.span_vm import freeze,fit,emit
G,Y,N=generate(4)
D,_=responses(G,Y,6)
k=0
for r,paid in cells(D):
 if len(r)<10:continue
 raw,probes=freeze(G[r].tolist(),Y[r].tolist(),paid)
 for j in r:
    def truth(w):
        s=0
        for q in w:s=G[j,s,q]
        return int(Y[j,s])
    rows=[(w,truth(w)) for w in complete(paid,probes)]
    assert rows[:16]==paid
    h=fit(raw,rows)
    p=emit(raw,h)
    for w in words(4):assert p.run(w+(0,))[-1]==truth(w)
    k+=1
print('large-cell smoke',k)
