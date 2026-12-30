from lab.certainty import *
G,Y,N=generate(4)
D,_=responses(G,Y,6)
for start in [[],[0],[0,1,2],[0,1,2,3,4,5,6],list(range(7,15))]:
 r=np.arange(len(D))
 for i in range(16):
    z=D[r].sum(0)
    j=start[i] if i<len(start) else z.argmax()
    r=r[D[r,j]==0]
    print(j,len(r),end=' / ')
 print()
